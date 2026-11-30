"""airlab job: a persisted Jobs job whose job parameters are the notebook's widgets.

`airlab run` submits through the AIR CLI, where widgets travel as the workload's `parameters`.
A scheduled or run-now job needs Jobs parameters instead, and `ai_runtime_task` cannot read them.
The orchestrated launcher (experiments/env-flexibility/vendored-wheels/orchestrated/) closes that
gap: a one-task job runs the `run_ai_runtime_job` notebook, Jobs maps each job parameter onto the
notebook widget of the same name, and the notebook forwards the values to the AIR run as
`hyperparameters.yaml`, the file the airlab runtime shim already reads for `dbutils.widgets.get`.

This module joins the two: every widget airlab parsed becomes one job parameter of that launcher
job. It plans the deployment (pure, testable) and carries it out with the Databricks CLI:

    <volume>/<name>/<name>.tar.gz          the staged project (main.py, shim, src/, vendor/)
    <volume>/<name>/jobs-environment.json  base environment, no dependencies (vendor/ has them)
    <workspace dir>/airlab_entry.sh        the command the AIR run executes
    <workspace dir>/tool/                  run_ai_runtime_job notebook + submit_ai_runtime_job.py
    <workspace dir>/experiments/           parent of the MLflow experiment (unless you name one)

Stdlib only. Nothing here has run against a workspace yet; treat it as unverified until
experiments/env-flexibility/airlab/NOTES.md records a receipt.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from . import aircli, textio
from . import project as pj

ORCHESTRATED = pj.REPO / "experiments" / "env-flexibility" / "vendored-wheels" / "orchestrated"
LAUNCHER_NOTEBOOK = "run_ai_runtime_job"
LAUNCHER_FILES = (LAUNCHER_NOTEBOOK + ".py", "submit_ai_runtime_job.py")
ENVIRONMENT_FILE = "jobs-environment.json"

_modules: dict[str, object] = {}


class JobError(RuntimeError):
    pass


def launcher():
    """The orchestrated `create_launcher_job` module (its `.submitter` is the Jobs submitter)."""
    if "launcher" not in _modules:
        path = ORCHESTRATED / "create_launcher_job.py"
        if not path.is_file():
            raise JobError(f"the Jobs launcher isn't in this checkout: {path}")
        spec = importlib.util.spec_from_file_location("airlab_create_launcher_job", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _modules["launcher"] = module
    return _modules["launcher"]


def databricks_exe() -> str:
    """The Databricks CLI: the one aircli selected, else `databricks` on PATH."""
    kind, exe = aircli.flavor()
    if kind == "databricks":
        return exe
    return shutil.which("databricks") or "databricks"


def widget_parameters(conv_params: dict[str, str], workload_text: str) -> dict[str, str]:
    """Every widget with its default: workload.yaml `parameters` over the notebook's own default."""
    params = dict(conv_params)
    params.update(pj.yaml_block_items(workload_text, "parameters"))
    return params


def split_parameters(params: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """(named, packed). Named ones become individual job parameters. A widget whose name Jobs or
    the launcher can't take as a job parameter is packed into the `workload_parameters` JSON
    default instead, so it still reaches the run with its default value."""
    submitter = launcher().submitter
    named, packed = {}, {}
    for name, value in params.items():
        try:
            submitter.parse_workload_parameter_names(name)
        except ValueError:
            packed[name] = value
        else:
            named[name] = value
    return named, packed


def environment_spec(version: str) -> dict:
    """Jobs environment for the AIR run: the managed AI base, no dependencies (vendor/ has them)."""
    return {"base_environment": f"workspace-base-environments/databricks_ai_v{version}",
            "dependencies": []}


@dataclass
class Plan:
    name: str
    volume_dir: str                 # /Volumes/... directory for the archive + environment spec
    workspace_dir: str              # /Workspace/... directory for the entry script + tool/
    archive: str                    # Volume path of the code archive
    environment_file: str           # Volume path of jobs-environment.json
    generated_environment: dict | None   # None when the caller supplied a wheelhouse spec
    command_path: str
    notebook_path: str
    deploy_tool: bool               # False when the caller pointed at a deployed launcher notebook
    mlflow_dir: str                 # parent directory of the MLflow experiment
    create_mlflow_dir: bool         # True when it is airlab's default, which deploy creates
    settings: dict
    named: dict[str, str]
    packed: dict[str, str]
    notes: list[str] = field(default_factory=list)


def plan(project: pj.Project, staged: pj.Staged, *, job_name: str, volume: str, workspace_dir: str,
         cluster_id: str = "", serverless: bool = False, usage_policy_name: str = "",
         usage_policy_id: str = "", accelerator: str = "", gpus: int | None = None,
         timeout_minutes: int | None = None, jobs_environment_file: str = "",
         notebook_path: str = "", mlflow_experiment_directory: str = "") -> Plan:
    """Everything `airlab job` will upload and the job settings it will create. No side effects."""
    text = staged.workload.read_text(encoding="utf-8")
    notes: list[str] = []
    volume_dir = f"{volume.rstrip('/')}/{project.name}"
    if not volume_dir.startswith("/Volumes/") or len(volume_dir.split("/")) < 6:
        raise JobError("--volume must be a /Volumes/<catalog>/<schema>/<volume>[/dir] path")
    workspace_dir = workspace_dir.rstrip("/")
    if not workspace_dir.startswith("/Workspace/"):
        raise JobError("--workspace-dir must be a /Workspace/... path")
    if jobs_environment_file and not jobs_environment_file.startswith("/Volumes/"):
        raise JobError("--jobs-environment-file must be a /Volumes path (a wheelhouse build's "
                       f"{ENVIRONMENT_FILE})")
    if pj.yaml_block_keys(text, "secrets"):
        raise JobError("workload.yaml has secrets, and the Jobs launcher has no secrets channel "
                       "yet: use `airlab run`, or remove the dbutils.secrets calls")
    if serverless and not usage_policy_id:
        raise JobError("--serverless needs --usage-policy-id (the job bills its launcher to it)")
    usage_policy_name = "" if usage_policy_id else (
        usage_policy_name or pj.yaml_scalar(text, "usage_policy_name") or "")
    if not (usage_policy_name or usage_policy_id):
        raise JobError("set usage_policy_name in workload.yaml, or pass --usage-policy-name / "
                       "--usage-policy-id")

    accelerator = accelerator or pj.yaml_scalar(text, "accelerator_type") or ""
    count = gpus or int(pj.yaml_scalar(text, "num_accelerators") or pj.gpus_per_node(accelerator))
    if count % pj.gpus_per_node(accelerator):
        raise JobError(f"{count} accelerator(s) is not a multiple of {pj.gpus_per_node(accelerator)} "
                       f"for {accelerator}: pass --nodes")
    minutes = timeout_minutes or int(pj.yaml_scalar(text, "timeout_minutes") or 60)
    version = pj.yaml_scalar(text, "version") or "5"

    named, packed = split_parameters(widget_parameters(staged.conversion.params, text))
    if packed:
        notes.append("not individual job parameters (name is reserved by the launcher or not a "
                     f"valid Jobs parameter name): {', '.join(sorted(packed))}; they are sent "
                     "with their defaults in workload_parameters")

    generated = None if jobs_environment_file else environment_spec(version)
    environment_file = jobs_environment_file or f"{volume_dir}/{ENVIRONMENT_FILE}"
    deploy_tool = not notebook_path
    notebook_path = notebook_path or f"{workspace_dir}/tool/{LAUNCHER_NOTEBOOK}"
    # The launcher wants the experiment's parent, which must exist and must not end in its name.
    create_mlflow_dir = not mlflow_experiment_directory
    mlflow_dir = mlflow_experiment_directory or f"{workspace_dir}/experiments"
    defaults = {
        "jobs_environment_file": environment_file,
        "code_source_path": f"{volume_dir}/{project.name}.tar.gz",
        "command_path": f"{workspace_dir}/{pj.ENTRY}",
        "experiment": pj.yaml_scalar(text, "experiment_name") or project.name,
        "mlflow_experiment_directory": mlflow_dir,
        "mlflow_run": pj.yaml_scalar(text, "mlflow_run_name") or project.name,
        "accelerator_type": accelerator,
        "accelerator_count": str(count),
        "timeout_seconds": str(minutes * 60),
    }
    defaults["usage_policy_id" if usage_policy_id else "usage_policy_name"] = (
        usage_policy_id or usage_policy_name)
    if packed:
        defaults["workload_parameters"] = json.dumps(packed, sort_keys=True)
    try:
        settings = launcher().build_job_settings(
            name=job_name, notebook_path=notebook_path, launcher_defaults=defaults,
            named_parameters=named, existing_cluster_id=cluster_id, serverless=serverless)
    except ValueError as e:
        raise JobError(str(e)) from e
    if serverless:
        settings["usage_policy_id"] = usage_policy_id
    return Plan(name=project.name, volume_dir=volume_dir, workspace_dir=workspace_dir,
                archive=defaults["code_source_path"], environment_file=environment_file,
                generated_environment=generated, command_path=defaults["command_path"],
                notebook_path=notebook_path, deploy_tool=deploy_tool, mlflow_dir=mlflow_dir,
                create_mlflow_dir=create_mlflow_dir, settings=settings,
                named=named, packed=packed, notes=notes)


# ── carrying it out with the Databricks CLI ───────────────────────────────────────────────

def _run(argv: list[str], what: str) -> str:
    try:
        r = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800)
    except FileNotFoundError:
        raise JobError(f"{argv[0]} not found: `airlab job` needs the Databricks CLI") from None
    except subprocess.TimeoutExpired:
        raise JobError(f"{what} timed out") from None
    if r.returncode != 0:
        raise JobError(f"{what} failed: {aircli.ANSI.sub('', r.stderr or r.stdout).strip()[-400:]}")
    return r.stdout


def _profile(profile: str | None) -> list[str]:
    return ["-p", profile] if profile else []


def current_user(profile: str | None) -> str:
    out = _run([databricks_exe(), "current-user", "me", "-o", "json", *_profile(profile)],
               "reading the current user")
    try:
        name = json.loads(out).get("userName")
    except ValueError:
        name = None
    if not name:
        raise JobError("couldn't read the workspace user name: pass --workspace-dir")
    return name


def build_archive(staged: pj.Staged) -> Path:
    """Package the staged directory as AIR requires: one enclosing directory, named for the project."""
    out = staged.dir.with_name(staged.dir.name + ".tar.gz")
    try:
        launcher().submitter.create_code_source_archive(staged.dir, out)
    except ValueError as e:
        raise JobError(str(e)) from e
    return out


def deploy(p: Plan, staged: pj.Staged, profile: str | None, say=print) -> None:
    """Upload the archive, the environment spec, the entry script and the launcher tool."""
    exe, prof = databricks_exe(), _profile(profile)
    archive = build_archive(staged)
    say(f"  archive   {archive.stat().st_size / 1e6:.1f} MB -> {p.archive}")
    _run([exe, "fs", "mkdir", f"dbfs:{p.volume_dir}", *prof], f"creating {p.volume_dir}")
    _run([exe, "fs", "cp", str(archive), f"dbfs:{p.archive}", "--overwrite", *prof],
         "uploading the code archive")
    with tempfile.TemporaryDirectory(prefix="airlab-job-") as tmp:
        if p.generated_environment is not None:
            spec = Path(tmp) / ENVIRONMENT_FILE
            textio.write(spec, json.dumps(p.generated_environment, indent=2) + "\n")
            _run([exe, "fs", "cp", str(spec), f"dbfs:{p.environment_file}", "--overwrite", *prof],
                 "uploading the environment spec")
            say(f"  env spec  {p.environment_file}")
        _run([exe, "workspace", "mkdirs", p.workspace_dir, *prof], f"creating {p.workspace_dir}")
        if p.create_mlflow_dir:
            _run([exe, "workspace", "mkdirs", p.mlflow_dir, *prof], f"creating {p.mlflow_dir}")
        _run([exe, "workspace", "import", p.command_path, "--file", str(staged.dir / pj.ENTRY),
              "--format", "AUTO", "--overwrite", *prof], "uploading the entry script")
        say(f"  command   {p.command_path}")
        if p.deploy_tool:
            tool = Path(tmp) / "tool"
            tool.mkdir()
            for name in LAUNCHER_FILES:
                shutil.copy2(ORCHESTRATED / name, tool / name)
            _run([exe, "workspace", "import-dir", str(tool), f"{p.workspace_dir}/tool",
                  "--overwrite", *prof], "uploading the launcher notebook")
            say(f"  launcher  {p.notebook_path}")


def create_or_reset(p: Plan, job_id: int | None, profile: str | None) -> int:
    """Create the launcher job, or reset `job_id` to the planned settings. Returns the job id."""
    exe, prof = databricks_exe(), _profile(profile)
    with tempfile.TemporaryDirectory(prefix="airlab-job-") as tmp:
        body = Path(tmp) / "body.json"
        if job_id is None:
            textio.write(body, json.dumps(p.settings))
            out = _run([exe, "api", "post", "/api/2.2/jobs/create", "--json", f"@{body}", *prof],
                       "creating the job")
            try:
                job_id = json.loads(out).get("job_id")
            except ValueError:
                job_id = None
            if job_id is None:
                raise JobError(f"Jobs create returned no job_id: {out.strip()[-300:]}")
        else:
            textio.write(body, json.dumps({"job_id": job_id, "new_settings": p.settings}))
            _run([exe, "api", "post", "/api/2.2/jobs/reset", "--json", f"@{body}", *prof],
                 f"resetting job {job_id}")
    return int(job_id)


def run_now_command(job_id: int, named: dict[str, str], profile: str | None) -> str:
    """A run-now command line that overrides the first widget, as a template."""
    body = {"job_id": job_id, "job_parameters": dict(list(named.items())[:1])}
    return textio.cmdline(["databricks", "jobs", "run-now", "--json", json.dumps(body), *_profile(profile)])


# ── remembered job id ─────────────────────────────────────────────────────────────────────

def saved_job(project: pj.Project) -> dict:
    path = project.state / "job.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except ValueError:
        return {}


def save_job(project: pj.Project, data: dict) -> None:
    project.state.mkdir(exist_ok=True)
    textio.write((project.state / "job.json"), json.dumps(data, indent=2) + "\n")
