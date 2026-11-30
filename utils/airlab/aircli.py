"""The one place that knows how to call AI Runtime's CLI.

Two binaries ship the same commands:

- the Databricks CLI, as `databricks air ...` (since v1.18; customer laptops have v1.20);
- the standalone `air` (pip package `databricks-air`), which this repo used first.

Both print the same JSON envelope, `{"v": 1, "ts": ..., "data": {...}}` or `{..., "error": {...}}`
(databricks/cli cmd/air/output.go says it matches the Python CLI's shape). They differ in spelling:

    standalone `air`               Databricks CLI
    air --json -p P <cmd>          databricks air <cmd> -o json -p P
    air get run <id>               databricks air get <id>
    air list runs                  databricks air list
    --override a=1 b=2             --override a=1 --override b=2   (repeatable Cobra flag; `b=2`
                                                                    would be a stray positional)

Selection: $AIRLAB_AIR (`databricks`, `air`, or a path to either), else `databricks` when its version
is at least 1.18, else `air` on PATH, else `databricks` (so printed commands still make sense and the
missing binary surfaces as a clear error when run). Stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess

ANSI = re.compile(r"\x1b\[[0-9;]*m")
MIN_DATABRICKS = (1, 18)  # `databricks air` moved out of `experimental` in v1.18.0

_cache: dict[str, tuple[str, str]] = {}


def databricks_version(exe: str = "databricks") -> tuple[int, int, int] | None:
    """(major, minor, patch) from `databricks version`, or None if it can't be run or parsed."""
    try:
        r = subprocess.run([exe, "version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"v?(\d+)\.(\d+)\.(\d+)", r.stdout + r.stderr)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def flavor() -> tuple[str, str]:
    """(kind, executable): kind is 'databricks' or 'air'. Cached per process."""
    if "x" in _cache:
        return _cache["x"]
    want = os.environ.get("AIRLAB_AIR", "").strip()
    if want:
        exe = shutil.which(want) or want
        kind = "air" if os.path.basename(exe).split(".")[0] == "air" else "databricks"
        result = (kind, exe)
    else:
        result = None
        dbx = shutil.which("databricks")
        if dbx:
            v = databricks_version(dbx)
            if v and v[:2] >= MIN_DATABRICKS:
                result = ("databricks", dbx)
        if result is None and shutil.which("air"):
            result = ("air", shutil.which("air"))
        if result is None:
            result = ("databricks", dbx or "databricks")
    _cache["x"] = result
    return result


def reset() -> None:
    """Forget the cached selection (tests, or after changing $AIRLAB_AIR)."""
    _cache.clear()


_SPELLING = {
    "get": {"air": ["get", "run"], "databricks": ["get"]},
    "list": {"air": ["list", "runs"], "databricks": ["list"]},
}


def override_args(overrides: list[str]) -> list[str]:
    """`--override` tokens in the selected CLI's form (one flag with many values, or repeated)."""
    if not overrides:
        return []
    kind, _ = flavor()
    if kind == "air":
        return ["--override", *overrides]
    out: list[str] = []
    for o in overrides:
        out += ["--override", o]
    return out


def argv(verb: str, *args: str, profile: str | None = None, json_out: bool = False) -> list[str]:
    """Full argv for an air subcommand. `args` follow the verb (ids, flags, override_args(...))."""
    kind, exe = flavor()
    words = _SPELLING.get(verb, {}).get(kind, [verb])
    prof = ["-p", profile] if profile else []
    if kind == "air":
        return [exe, *(["--json"] if json_out else []), *prof, *words, *args]
    return [exe, "air", *words, *args, *(["-o", "json"] if json_out else []), *prof]


def parse_envelope(text: str) -> dict | None:
    """The first JSON object in `text` that looks like an air envelope (has `data` or `error`).

    Tolerates a non-JSON preamble (the standalone CLI prints `[INFO] Using Profile:` first) and
    pretty-printed, multi-line JSON (the Databricks CLI may indent it)."""
    dec = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict) and ("data" in obj or "error" in obj):
            return obj
        i = text.find("{", end)
    return None


def call_json(argv_: list[str], cwd: str | None = None,
              timeout: int = 120) -> tuple[int, dict | None, dict | None, str]:
    """Run a JSON-mode argv. Returns (returncode, data, error, raw_text_without_ansi)."""
    try:
        r = subprocess.run(argv_, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=cwd, timeout=timeout)
    except FileNotFoundError:
        return 127, None, None, f"{argv_[0]} not found on PATH (need Databricks CLI >= 1.18 or `air`)"
    except subprocess.TimeoutExpired:
        return 124, None, None, f"{' '.join(argv_[:3])} timed out after {timeout}s"
    env = parse_envelope(r.stdout) or parse_envelope(r.stderr)
    data = env.get("data") if env else None
    err = env.get("error") if env else None
    return r.returncode, data, err, ANSI.sub("", r.stdout + r.stderr).strip()
