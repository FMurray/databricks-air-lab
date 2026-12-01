"""Notebook globals for a converted notebook running under AI Runtime. Staged by airlab.

An AIR workload runs a shell command in a container, not a notebook, so `dbutils`, `display` and
friends don't exist there (never observed in this repo's AIR runs; the repo always stubs them).
The converted script imports this module first. It covers what a training notebook usually
touches and fails loudly on the rest:

- dbutils.widgets: values come from the workload's `parameters` (the run's hyperparameters.yaml,
  at $HYPERPARAMETERS_PATH), falling back to the widget's default.
- dbutils.secrets.get(scope, key): reads the env var airlab maps to that secret in the workload's
  `secrets` block (see secret_env_name).
- dbutils.notebook.exit(value): prints `AIRLAB_NOTEBOOK_EXIT <value>` and ends the script (exit 0).
- dbutils.library.restartPython(): no-op (packages come from vendor/, already on PYTHONPATH).
- dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get(): where
  the notebook sits in the run's code, `<code>/src/<name>` (no extension, as in a workspace), so
  a path built relative to it finds the files shipped in src/. Other context calls raise.
- display / displayHTML: print.
- Anything else on dbutils (fs, jobs, notebook.run, ...): raises NotImplementedError naming it.

Stdlib only: it must import before any vendored package does.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

EXIT_SENTINEL = "AIRLAB_NOTEBOOK_EXIT"


def secret_env_name(scope: str, key: str) -> str:
    """Env var name airlab uses for dbutils.secrets.get(scope, key). Shared with the converter."""
    return "AIRLAB_SECRET__" + re.sub(r"[^A-Za-z0-9]+", "_", f"{scope}__{key}").upper()


def _flat_yaml(text: str) -> dict:
    """Top-level `key: value` pairs from a flat YAML map (fallback when PyYAML isn't importable)."""
    out = {}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#") or line[:1].isspace():
            continue
        key, sep, value = line.partition(":")
        if not sep:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key.strip().strip("\"'")] = value
    return out


def load_params(path: str | None = None) -> dict:
    """The run's parameters: hyperparameters.yaml at $HYPERPARAMETERS_PATH, or {} if absent."""
    path = path or os.environ.get("HYPERPARAMETERS_PATH")
    if not path or not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        import yaml  # present in the AI environment; fall back if a slim image lacks it

        data = yaml.safe_load(text) or {}
    except ImportError:
        try:
            data = json.loads(text)  # the Jobs launcher writes the file as JSON (valid YAML)
        except ValueError:
            data = _flat_yaml(text)
    return {str(k): v for k, v in data.items()} if isinstance(data, dict) else {}


def _as_widget_value(v) -> str:
    """Widgets always return strings; mirror that for YAML-typed parameter values."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, dict)):
        return json.dumps(v)
    return "" if v is None else str(v)


class _Widgets:
    def __init__(self) -> None:
        self._defaults: dict[str, str] = {}
        self._params: dict | None = None

    def _p(self) -> dict:
        if self._params is None:
            self._params = load_params()
        return self._params

    def _define(self, name, defaultValue="", *args, **kwargs) -> None:
        self._defaults[name] = _as_widget_value(defaultValue)

    text = dropdown = combobox = multiselect = _define

    def get(self, name: str) -> str:
        params = self._p()
        if name in params:
            return _as_widget_value(params[name])
        if name in self._defaults:
            return self._defaults[name]
        raise ValueError(f"widget {name!r} has no value under AIR: add it to the workload's "
                         f"`parameters`, or pass `airlab run --param {name}=...`")

    def getArgument(self, name: str, defaultValue=None):
        try:
            return self.get(name)
        except ValueError:
            return defaultValue

    def getAll(self) -> dict:
        merged = dict(self._defaults)
        merged.update({k: _as_widget_value(v) for k, v in self._p().items()})
        return merged

    def remove(self, name: str) -> None:
        self._defaults.pop(name, None)

    def removeAll(self) -> None:
        self._defaults.clear()


class _Secrets:
    def get(self, scope: str, key: str) -> str:
        name = secret_env_name(scope, key)
        value = os.environ.get(name)
        if value is None:
            raise KeyError(f"secret {scope}/{key} isn't mapped: the workload's `secrets` block needs "
                           f"`{name}: {scope}/{key}` (airlab init adds literal calls it finds)")
        return value

    def getBytes(self, scope: str, key: str) -> bytes:
        return self.get(scope, key).encode()


_notebook_source = "notebook"


def _airlab_notebook(source: str) -> None:
    """Called first by the generated script: the notebook's path relative to the staged code."""
    global _notebook_source
    _notebook_source = source


def notebook_path() -> str:
    """The notebook's location in the run's code, without its extension (as a workspace path has
    none): <directory of this file>/src/<name>. Its dirname is where src/ files were shipped."""
    base = os.path.dirname(os.path.abspath(__file__))
    rel = os.path.splitext(_notebook_source)[0]
    return _NotebookPath(os.path.join(base, *rel.split("/")))


class _NotebookPath(str):
    """A path string. Notebooks often write `"/Workspace" + notebookPath` to reach the file system;
    here the path is already a real one, so that prefix is dropped."""

    def __radd__(self, other):
        if isinstance(other, str) and other.rstrip("/") == "/Workspace":
            return str(self)
        return str(other) + str(self)


class _Option:
    def __init__(self, value) -> None:
        self._value = value

    def get(self):
        return self._value

    def getOrElse(self, default=None):
        return self._value

    def isDefined(self) -> bool:
        return True


class _Context:
    def notebookPath(self) -> _Option:
        return _Option(notebook_path())

    def __getattr__(self, attr: str):
        raise NotImplementedError(f"notebook context `{attr}` isn't available under AI Runtime "
                                  "(only notebookPath() is)")


class _ContextNotebook:
    def getContext(self) -> _Context:
        return _Context()


class _EntryPoint:
    """`dbutils.notebook.entry_point.getDbutils().notebook().getContext()`, as far as scripts use it."""

    def getDbutils(self) -> "_EntryPoint":
        return self

    def notebook(self) -> _ContextNotebook:
        return _ContextNotebook()


class _Notebook:
    entry_point = _EntryPoint()

    def getContext(self) -> _Context:
        return _Context()

    def exit(self, value="") -> None:
        print(f"{EXIT_SENTINEL} {value}", flush=True)
        raise SystemExit(0)

    def run(self, *args, **kwargs):
        raise NotImplementedError("dbutils.notebook.run isn't available under AI Runtime: import the "
                                  "other notebook's code as a module instead")


class _Library:
    def restartPython(self) -> None:
        print("airlab: dbutils.library.restartPython() skipped (packages come from vendor/)",
              file=sys.stderr, flush=True)


class _Unavailable:
    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attr: str):
        raise NotImplementedError(f"dbutils.{self._name}.{attr} isn't available under AI Runtime; "
                                  "read /Workspace or /Volumes paths with ordinary file I/O instead")


class DBUtils:
    def __init__(self) -> None:
        self.widgets = _Widgets()
        self.secrets = _Secrets()
        self.notebook = _Notebook()
        self.library = _Library()
        self.entry_point = _EntryPoint()

    def __getattr__(self, attr: str):
        return _Unavailable(attr)


dbutils = DBUtils()


def display(*objs, **kwargs) -> None:
    for o in objs:
        if hasattr(o, "show") and callable(o.show):
            o.show()
        elif hasattr(o, "to_string") and callable(o.to_string):
            print(o.to_string())
        else:
            print(o)


def displayHTML(html) -> None:
    print(html)


def _airlab_sh(script: str) -> None:
    """A converted `%sh` cell: run it with bash, fail the script if it fails."""
    subprocess.run(["bash", "-ec", script], check=True)
