"""Convert a Databricks source-format notebook (.py) into a script AI Runtime can run.

Input is what Workspace > Export > "Source file" produces: a `# Databricks notebook source` header,
cells separated by `# COMMAND ----------`, and magic/markdown cells written as `# MAGIC` comments.
Output is one Python script that imports the airlab runtime shim (runtime/airlab_runtime.py) for
`dbutils` / `display`, plus what the notebook implies for the workload:

- requirements: packages from `%pip install` cells (they become vendored packages, not installs);
- params: literal `dbutils.widgets.<kind>("name", "default")` definitions (workload `parameters`);
- secrets: literal `dbutils.secrets.get("scope", "key")` calls (workload `secrets` block);
- findings: what won't work under AIR, by severity. `error` blocks submission.

Running converted notebooks under AIR has no receipt yet: treat it as unverified until one exists.
.ipynb isn't handled; export the notebook as "Source file" instead. Stdlib only.
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field

from .runtime.airlab_runtime import secret_env_name

HEADER = "# Databricks notebook source"
# Source exports of non-Python notebooks: AIR runs a Python script, so these never convert.
OTHER_HEADERS = {"-- Databricks notebook source": "SQL", "// Databricks notebook source": "Scala"}
OTHER_SUFFIXES = {".sql": "SQL", ".scala": "Scala", ".r": "R"}
# Any of these anywhere in the notebook means it plausibly wants a GPU.
_GPU_HINT = re.compile(r"\b(torch|cuda|tensorflow|keras|jax|xgboost|lightgbm|catboost|cudf|cuml|"
                       r"vllm|transformers|accelerate|deepspeed|nvidia|tritonclient|onnxruntime)\b")


def non_python_language(first_line: str, suffix: str = "") -> str | None:
    """'SQL' / 'Scala' / 'R' for a non-Python notebook export, else None."""
    return OTHER_HEADERS.get(first_line.strip()) or OTHER_SUFFIXES.get(suffix.lower())
CELL_SEP = re.compile(r"^# COMMAND -{10,}\s*$")
DBTITLE = re.compile(r"^# DBTITLE ")
MAGIC_PREFIX = "# MAGIC"

ERROR, WARN, INFO = "error", "warn", "info"

# Line magics that only matter interactively; dropped.
_IPYTHON_ONLY = {"%matplotlib", "%config", "%load_ext", "%autoreload", "%reload_ext", "%env"}
# Restarting the interpreter only matters after an install; a script has nothing to pick up.
_RESTART = {"%restart_python"}
# %pip flags that take a value (skipped with it) and ones that don't.
_PIP_VALUE_FLAGS = {"-i", "--index-url", "--extra-index-url", "-f", "--find-links", "-c",
                    "--constraint", "--trusted-host"}
_PIP_FLAGS = {"-q", "--quiet", "-U", "--upgrade", "--no-deps", "--force-reinstall",
              "--no-cache-dir", "--pre", "--ignore-installed", "-qq", "-qqq", "--user"}

_WIDGET_DEF = re.compile(
    r"dbutils\.widgets\.(text|dropdown|combobox|multiselect)\(\s*"
    r"(?:name\s*=\s*)?(['\"])(?P<name>[^'\"]+)\2\s*,\s*"
    r"(?:defaultValue\s*=\s*)?(['\"])(?P<default>[^'\"]*)\4")
_WIDGET_ANY = re.compile(r"dbutils\.widgets\.(text|dropdown|combobox|multiselect)\(")
_WIDGET_GET = re.compile(r"dbutils\.widgets\.(?:get|getArgument)\(\s*(['\"])(?P<name>[^'\"]+)\1")
_SECRET_GET = re.compile(
    r"dbutils\.secrets\.get(?:Bytes)?\(\s*(?:scope\s*=\s*)?(['\"])(?P<scope>[^'\"]+)\1\s*,\s*"
    r"(?:key\s*=\s*)?(['\"])(?P<key>[^'\"]+)\3")
_SECRET_ANY = re.compile(r"dbutils\.secrets\.get(?:Bytes)?\(")

# (pattern, severity, message) for python code lines.
_CODE_CHECKS = [
    (re.compile(r"\bdbutils\.fs\."), ERROR,
     "dbutils.fs isn't available under AIR; use ordinary file I/O on /Workspace or /Volumes paths"),
    (re.compile(r"\bdbutils\.notebook\.run\("), ERROR,
     "dbutils.notebook.run isn't available under AIR; import the other notebook's code as a module"),
    (re.compile(r"\bdbutils\.(jobs|data|credentials|preview|meta)\."), ERROR,
     "this dbutils module isn't available under AIR"),
    (re.compile(r"\bdbutils\.(notebook\.)?entry_point\b"), WARN,
     "notebook context: only notebookPath() works under AIR. It returns where the notebook sits "
     "in the run's code (<code>/src/<name>), so paths built relative to it find the files in "
     "src/; any other context call raises"),
    (re.compile(r"\bspark\b"), WARN,
     "uses `spark`: whether a Spark session exists inside an AIR container is unverified"),
    (re.compile(r"\bdisplay(HTML)?\("), INFO, "display()/displayHTML() print instead of rendering"),
    (re.compile(r"/Workspace/Shared\b|['\"]/Shared/"), WARN,
     "path under /Shared: not every workspace has one; prefer /Workspace/Users/<you> or a volume"),
    (re.compile(r"dbfs:/|['\"]/dbfs/"), WARN, "DBFS path: check it's reachable from AIR"),
    (re.compile(r"\bdbutils\.library\.restartPython\(\)"), INFO,
     "restartPython() is a no-op (packages come from vendor/)"),
]


@dataclass
class Finding:
    severity: str
    line: int  # 1-based line in the notebook file (0 = whole file)
    message: str

    def render(self, path: str = "") -> str:
        where = f"{path}:{self.line}" if self.line else (path or "notebook")
        return f"{self.severity.upper():5} {where}  {self.message}"


@dataclass
class Conversion:
    script: str
    is_notebook: bool
    cells: int = 0
    requirements: list[str] = field(default_factory=list)
    params: dict[str, str] = field(default_factory=dict)
    secrets: dict[str, str] = field(default_factory=dict)  # env var name -> "scope/key"
    findings: list[Finding] = field(default_factory=list)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == ERROR]


def _split_cells(lines: list[str]) -> list[tuple[int, list[str]]]:
    """[(first_line_number, lines)] for each cell, header line excluded. Line numbers are 1-based."""
    cells: list[tuple[int, list[str]]] = []
    start, cur = 2, []
    for i, line in enumerate(lines[1:], start=2):
        if CELL_SEP.match(line):
            cells.append((start, cur))
            start, cur = i + 1, []
        else:
            cur.append(line)
    cells.append((start, cur))
    return cells


def _strip_magic(line: str) -> str:
    if line.startswith(MAGIC_PREFIX + " "):
        return line[len(MAGIC_PREFIX) + 1:]
    return line[len(MAGIC_PREFIX):]


def _pip_requirements(body: list[str], first_line: int, conv: Conversion) -> None:
    """Collect package specs from a %pip cell (continuations joined)."""
    joined, buf = [], ""
    for raw in body:
        part = raw.rstrip()
        if part.endswith("\\"):
            buf += part[:-1] + " "
            continue
        joined.append(buf + part)
        buf = ""
    if buf:
        joined.append(buf)
    for cmd in joined:
        cmd = cmd.strip()
        if not cmd:
            continue
        try:
            tokens = shlex.split(cmd)
        except ValueError:
            conv.findings.append(Finding(ERROR, first_line, f"can't parse %pip line: {cmd}"))
            continue
        if tokens[:1] != ["%pip"]:
            continue
        if tokens[1:2] != ["install"]:
            conv.findings.append(Finding(WARN, first_line, f"skipped `{cmd}` (only %pip install is used)"))
            continue
        it = iter(tokens[2:])
        for tok in it:
            if tok in _PIP_VALUE_FLAGS:
                next(it, None)
                conv.findings.append(Finding(INFO, first_line,
                                             f"ignored `{tok}`: airlab deps chooses the package source"))
            elif tok in ("-r", "--requirement"):
                req_file = next(it, "")
                conv.findings.append(Finding(WARN, first_line,
                                             f"`%pip install -r {req_file}`: copy that file's lines "
                                             "into the project's requirements.txt"))
            elif tok in _PIP_FLAGS or tok.startswith("-"):
                continue
            elif tok not in conv.requirements:
                conv.requirements.append(tok)


def _check_code(lines: list[str], first_line: int, conv: Conversion,
                widget_gets: dict[str, int]) -> None:
    for offset, line in enumerate(lines):
        # Skip comment-only lines; scan the rest whole (cutting at `#` would split string literals).
        code = line
        if not code.strip() or code.lstrip().startswith("#"):
            continue
        lineno = first_line + offset
        for pattern, severity, message in _CODE_CHECKS:
            if pattern.search(code):
                conv.findings.append(Finding(severity, lineno, message))
        literal_defs = list(_WIDGET_DEF.finditer(code))
        for m in literal_defs:
            conv.params.setdefault(m.group("name"), m.group("default"))
        if len(_WIDGET_ANY.findall(code)) > len(literal_defs):
            conv.findings.append(Finding(WARN, lineno, "widget defined with a non-literal name or "
                                         "default: add it to the workload's `parameters` by hand"))
        for m in _WIDGET_GET.finditer(code):
            widget_gets.setdefault(m.group("name"), lineno)
        literal_secrets = list(_SECRET_GET.finditer(code))
        for m in literal_secrets:
            scope, key = m.group("scope"), m.group("key")
            conv.secrets[secret_env_name(scope, key)] = f"{scope}/{key}"
        if len(_SECRET_ANY.findall(code)) > len(literal_secrets):
            conv.findings.append(Finding(WARN, lineno, "secret read with a non-literal scope or key: "
                                         "map it in the workload's `secrets` block by hand"))


def convert(text: str, source_name: str = "notebook") -> Conversion:
    """Convert notebook source text. A file without the notebook header is used as a plain script."""
    lines = text.splitlines()
    lang = non_python_language(lines[0] if lines else "")
    if lang:
        conv = Conversion(script="raise SystemExit('airlab: not a Python notebook')\n", is_notebook=False)
        conv.findings.append(Finding(ERROR, 1, f"{lang} notebook: AIR runs Python; run this one in the "
                                     "workspace on a SQL warehouse or serverless notebook compute"))
        return conv
    if not lines or lines[0].strip() != HEADER:
        conv = Conversion(script=text if text.endswith("\n") else text + "\n", is_notebook=False)
        conv.findings.append(Finding(INFO, 0, "not a Databricks source export (no header line): "
                                     "used as a plain script, no dbutils shim"))
        return conv

    conv = Conversion(script="", is_notebook=True)
    out = [
        f"# Generated by airlab from {source_name}. Don't edit: change the notebook and re-run airlab.",
        "from airlab_runtime import dbutils, display, displayHTML, _airlab_sh, _airlab_notebook  # noqa: F401",
        f"_airlab_notebook({source_name!r})",
        "",
    ]
    widget_gets: dict[str, int] = {}
    cells = _split_cells(lines)
    for n, (first, body) in enumerate(cells, start=1):
        # Leading blanks and the cell's `# DBTITLE` line go, keeping `first` on the first kept line.
        while body and (not body[0].strip() or DBTITLE.match(body[0])):
            body.pop(0)
            first += 1
        body = [ln for ln in body if not DBTITLE.match(ln)]
        while body and not body[-1].strip():
            body.pop()
        if not body:
            continue
        conv.cells += 1
        out.append(f"# ---- cell {n} (notebook line {first}) ----")
        if all(ln.startswith(MAGIC_PREFIX) for ln in body if ln.strip()):
            magic = [_strip_magic(ln) for ln in body]
            head = magic[0].strip().split()[0] if magic[0].strip() else ""
            if head in ("%md", "%md-sandbox"):
                out += ["# " + ln if ln.strip() else "#" for ln in magic]
            elif head == "%pip":
                _pip_requirements(magic, first, conv)
                out += ["# " + ln for ln in magic]
                out.append("# (packages above are vendored by `airlab deps`, not installed at run time)")
            elif head == "%sh":
                script = "\n".join(magic[1:]) if magic[0].strip() == "%sh" else \
                    "\n".join([magic[0].strip()[len("%sh"):].strip(), *magic[1:]])
                out.append(f"_airlab_sh({script!r})")
                conv.findings.append(Finding(WARN, first, "%sh cell runs with bash in the AIR container; "
                                             "check the commands exist there"))
            elif head == "%python":
                rest = [magic[0].strip()[len("%python"):].lstrip(), *magic[1:]]
                _check_code(rest, first, conv, widget_gets)
                out += rest
            elif head == "%run":
                conv.findings.append(Finding(ERROR, first, f"`{magic[0].strip()}`: %run isn't supported; "
                                             "import the other notebook's code as a module (put it in src/)"))
                out.append(f"raise NotImplementedError({magic[0].strip()!r})")
            elif head in _RESTART:
                out.append(f"# dropped: {magic[0].strip()}")
                conv.findings.append(Finding(INFO, first, f"{head} is skipped (packages come from "
                                             "vendor/, there is nothing to restart for)"))
            elif head in _IPYTHON_ONLY:
                out.append(f"# dropped: {magic[0].strip()}")
            else:
                conv.findings.append(Finding(ERROR, first, f"{head or 'magic'} cell can't run under AIR "
                                             "(only Python, %pip, %sh and %md cells convert)"))
                out.append(f"raise NotImplementedError({(head or 'magic') + ' cell'!r})")
        else:
            _check_code(body, first, conv, widget_gets)
            out += body
        out.append("")

    if any(f.message.startswith("uses `spark`") for f in conv.findings) and not _GPU_HINT.search(text):
        conv.findings.append(Finding(WARN, 0, "uses Spark and no GPU library: this looks like a Spark/SQL "
                                     "job, not GPU work. AIR would run it on a GPU, and a Spark session "
                                     "there is unverified; serverless notebook compute is the usual home"))
    for name, lineno in widget_gets.items():
        if name not in conv.params:
            conv.findings.append(Finding(WARN, lineno, f"widget {name!r} is read but never defined with a "
                                         "literal default: add it to the workload's `parameters`"))
    # One finding per (severity, line, message).
    seen, uniq = set(), []
    for f in conv.findings:
        k = (f.severity, f.line, f.message)
        if k not in seen:
            seen.add(k)
            uniq.append(f)
    conv.findings = uniq
    conv.script = "\n".join(out).rstrip() + "\n"
    return conv
