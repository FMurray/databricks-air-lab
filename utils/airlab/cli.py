"""airlab: take an existing Databricks notebook to an AI Runtime run, with vendored packages.

    airlab init <name> --from notebook.py            scaffold a project from a source export
    airlab init <name> --from-workspace /Users/... -p <profile>   ...or export it for you
    airlab deps <name> --index-url <mirror>          vendor what the base env lacks
                       --find-links <wheel dir>      ...from wheels you already have
                       --from-volume /Volumes/...    ...from a classic-cluster wheelhouse build
    airlab check <name> [-p <profile>]               preflight (+ remote dry run with -p)
    airlab run <name> -p <profile> [--hw ..] [--nodes N] [--param k=v] [--confirm-spend] [--watch]
    airlab job <name> -p <profile> --volume /Volumes/... --cluster-id <id>
                                                     a Jobs job; each widget is a job parameter
    airlab status <name|run-id> -p <profile>
    airlab logs <name|run-id> -p <profile> [--node N]
    airlab list

Plain argparse and the standard library only: works with python3, git and the Databricks CLI
(>= 1.18, which includes `databricks air`). Submitting a converted notebook to AIR has no live
receipt yet, and neither has `airlab job`; treat both paths as unverified until one is recorded.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from . import aircli, deps, jobs, textio
from . import notebook as nb
from . import project as pj

SEV_ORDER = {nb.ERROR: 0, nb.WARN: 1, nb.INFO: 2}


def _p(*parts) -> None:
    print(*parts, flush=True)


def _err(msg: str) -> int:
    print(f"airlab: {msg}", file=sys.stderr, flush=True)
    return 2


def _findings(conv: nb.Conversion, path: str, show_info: bool = True) -> None:
    for f in sorted(conv.findings, key=lambda f: (SEV_ORDER[f.severity], f.line)):
        if f.severity == nb.INFO and not show_info:
            continue
        _p("  " + f.render(path))


def _size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


# ── init ──────────────────────────────────────────────────────────────────────────────────

def _export_from_workspace(path: str, profile: str | None, dest_dir: Path) -> Path:
    dest = dest_dir / (Path(path).name + ".py")
    cmd = ["databricks", "workspace", "export", path, "--format", "SOURCE", "--file", str(dest)]
    if profile:
        cmd += ["-p", profile]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise pj.ProjectError(f"exporting {path} failed: {(r.stderr or r.stdout).strip()[-300:]}")
    return dest


def cmd_init(a) -> int:
    with tempfile.TemporaryDirectory(prefix="airlab-export-") as tmp:
        if a.from_workspace:
            src = _export_from_workspace(a.from_workspace, a.profile, Path(tmp))
        else:
            src = Path(a.from_file)
        project, conv = pj.init(a.name, src, accelerator=a.hw, nodes=a.nodes, launcher=a.launcher,
                                timeout_minutes=a.timeout, force=a.force)
    rel = project.dir
    try:
        rel = project.dir.relative_to(Path.cwd())
    except ValueError:
        pass
    _p(f"created {rel}/  ({conv.cells} cells from {project.notebook})")
    _p(f"  workload.yaml     {a.hw} x{a.nodes} node(s), env v5, launcher {a.launcher}")
    _p(f"  requirements.txt  {len(conv.requirements)} from %pip: {', '.join(conv.requirements) or '(none)'}")
    if conv.params:
        _p(f"  parameters        {', '.join(f'{k}={v!r}' for k, v in conv.params.items())}")
    if conv.secrets:
        _p(f"  secrets           {', '.join(conv.secrets.values())}")
    if conv.findings:
        _p("findings:")
        _findings(conv, project.notebook)
    _p("next:")
    _p(f"  1. review {rel}/requirements.txt and workload.yaml")
    _p(f"  2. ./airlab deps {a.name} --index-url <mirror>      (or --find-links <dir of wheels>)")
    _p(f"  3. ./airlab check {a.name} -p <profile>")
    _p(f"  4. ./airlab run {a.name} -p <profile> --dry-run, then without --dry-run")
    if conv.errors:
        _p(f"fix the {len(conv.errors)} error(s) in the notebook first; `airlab init {a.name} "
           "--from <file> --force` re-imports it.")
    return 0


# ── deps ──────────────────────────────────────────────────────────────────────────────────

def cmd_deps(a) -> int:
    project = pj.load(a.name)
    find_links = list(a.find_links or [])
    if a.from_volume:
        dest = project.state / "wheelhouse"
        _p(f"copying {a.from_volume} -> {dest}")
        find_links.append(str(deps.pull_volume(a.from_volume, dest, a.profile)))
    source = deps.Source(index_url=a.index_url or project.index_url or deps.env_index_url(),
                         find_links=find_links or project.find_links or None)
    if a.save:
        project.index_url = a.index_url or project.index_url
        project.find_links = list(a.find_links or project.find_links)
        project.save()
    reqs = deps.requirement_lines(project.dir / "requirements.txt")
    _p(f"resolving {len(reqs)} requirement(s) against the env v5 base for linux x86_64 / CPython 3.12"
       f"  [{deps.pick_tool(a.tool)}; {source.describe()}]")
    res = deps.vendor(project.dir, source, tool=a.tool)
    if not reqs:
        _p("no requirements: vendor/ is empty")
        return 0
    _p(f"resolved {res.resolved} package(s): {res.in_base} already in the base env, "
       f"{len(res.vendored)} vendored ({_size(res.bytes)})")
    for n, v in res.vendored:
        _p(f"  + {n}=={v}")
    _p(f"next: ./airlab check {a.name}")
    return 0


# ── check ─────────────────────────────────────────────────────────────────────────────────

class Report:
    def __init__(self) -> None:
        self.items: list[tuple[str, str]] = []

    def add(self, severity: str, msg: str) -> None:
        self.items.append((severity, msg))

    @property
    def errors(self) -> int:
        return sum(1 for s, _ in self.items if s == nb.ERROR)

    def print(self) -> None:
        for s, m in sorted(self.items, key=lambda x: SEV_ORDER[x[0]]):
            _p(f"  {s.upper():5} {m}")


def preflight(project: pj.Project) -> tuple[Report, pj.Staged]:
    rep = Report()
    kind, exe = aircli.flavor()
    if kind == "databricks":
        v = aircli.databricks_version(exe)
        if v is None:
            rep.add(nb.ERROR, "no AI Runtime CLI: install Databricks CLI >= 1.18 (includes `databricks air`)")
        elif v[:2] < aircli.MIN_DATABRICKS:
            rep.add(nb.ERROR, f"Databricks CLI {'.'.join(map(str, v))} has no `air` command (need >= 1.18)")
        else:
            rep.add(nb.INFO, f"submits with `databricks air` (CLI {'.'.join(map(str, v))})")
    else:
        rep.add(nb.INFO, f"submits with standalone `air` ({exe})")

    staged = pj.stage(project)
    conv = staged.conversion
    for f in conv.findings:
        where = f"{project.notebook}:{f.line}" if f.line else project.notebook
        rep.add(f.severity, f"{where}  {f.message}")

    text = project.workload.read_text(encoding="utf-8")
    version = pj.yaml_scalar(text, "version")
    if version is None:
        rep.add(nb.ERROR, 'workload.yaml: pin environment.version: "5" (the CLI defaults to 6 when unset)')
    elif version != "5":
        rep.add(nb.WARN, f"workload.yaml: environment version {version}, but vendor/ is resolved against v5")
    if pj.yaml_scalar(text, "root_path") != ".":
        rep.add(nb.ERROR, "workload.yaml: code_source root_path must be . (the staged directory)")
    command = pj.yaml_scalar(text, "command") or ""
    if pj.ENTRY not in command:
        rep.add(nb.WARN, f"workload.yaml: command doesn't run {pj.ENTRY}, so vendor/ isn't on PYTHONPATH")
    if not pj.yaml_scalar(text, "accelerator_type"):
        rep.add(nb.ERROR, "workload.yaml: compute.accelerator_type is missing")
    params = set(pj.yaml_block_keys(text, "parameters"))
    for name in conv.params:
        if name not in params:
            rep.add(nb.WARN, f"widget {name!r} isn't in workload.yaml parameters: its notebook default "
                    f"({conv.params[name]!r}) is used")
    secrets = set(pj.yaml_block_keys(text, "secrets"))
    for env, scope_key in conv.secrets.items():
        if env not in secrets:
            rep.add(nb.ERROR, f"dbutils.secrets.get for {scope_key} needs `{env}: {scope_key}` "
                    "under secrets: in workload.yaml")

    reqs = project.dir / "requirements.txt"
    vendor = project.dir / "vendor"
    manifest = deps.read_manifest(vendor)
    if deps.requirement_lines(reqs):
        if manifest is None:
            rep.add(nb.ERROR, f"requirements.txt lists packages but vendor/ isn't built: ./airlab deps {project.name} ...")
        else:
            built = datetime.strptime(manifest["built_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            if datetime.fromtimestamp(reqs.stat().st_mtime, timezone.utc) > built:
                rep.add(nb.WARN, "requirements.txt changed after vendor/ was built: re-run airlab deps")
            missing = deps.missing_from_vendor(vendor, manifest.get("packages", []))
            if missing:
                rep.add(nb.ERROR, f"vendor/ is missing {', '.join(missing)}: re-run airlab deps")
            else:
                rep.add(nb.INFO, f"vendor/: {len(manifest.get('packages', []))} package(s) beyond the "
                        f"base env, from {manifest.get('source')}")

    dropped, note = pj.dropped_from_snapshot(staged)
    if dropped is None:
        rep.add(nb.WARN, f"couldn't predict the snapshot: {note}")
    elif dropped:
        shown = ", ".join(dropped[:8]) + (f" (+{len(dropped) - 8} more)" if len(dropped) > 8 else "")
        rep.add(nb.ERROR, f"the snapshot would drop {len(dropped)} file(s) via git ignore rules: {shown}")
    else:
        rep.add(nb.INFO, f"snapshot: {staged.files} files, {_size(staged.bytes)}, nothing dropped"
                + (f" ({note})" if note else ""))
    if staged.bytes > 1024 ** 3:
        rep.add(nb.WARN, f"snapshot is {_size(staged.bytes)}: uploads that large are untested")
    return rep, staged


def _dry_run_remote(staged: pj.Staged, profile: str | None) -> tuple[bool, str]:
    argv = aircli.argv("run", "--file", "workload.yaml", "--dry-run", profile=profile, json_out=True)
    rc, data, err, raw = aircli.call_json(argv, cwd=str(staged.dir), timeout=600)
    if data and data.get("status") == "DRY_RUN_OK":
        return True, "remote dry run: DRY_RUN_OK (config valid in the workspace, nothing submitted)"
    msg = (err or {}).get("message") or raw[-400:] or f"exit {rc}"
    return False, f"remote dry run failed: {_auth_hint(msg, profile)}"


def cmd_check(a) -> int:
    project = pj.load(a.name)
    rep, staged = preflight(project)
    if a.profile and rep.errors == 0:
        ok, msg = _dry_run_remote(staged, a.profile)
        rep.add(nb.INFO if ok else nb.ERROR, msg)
    _p(f"check {project.name}  (staged at {staged.dir})")
    rep.print()
    warns = sum(1 for s, _ in rep.items if s == nb.WARN)
    _p(f"{rep.errors} error(s), {warns} warning(s)" +
       ("" if rep.errors else f"; next: ./airlab run {project.name} -p <profile> --dry-run"))
    return 1 if rep.errors else 0


# ── run ───────────────────────────────────────────────────────────────────────────────────

def _overrides(a, text: str) -> tuple[list[str], str, str | None]:
    """(override tokens, accelerator after overrides, error)."""
    ovs: list[str] = []
    acc = a.hw or pj.yaml_scalar(text, "accelerator_type") or ""
    if a.hw:
        ovs.append(f"compute.accelerator_type={a.hw}")
    if a.nodes and a.gpus:
        return [], acc, "pass --nodes or --gpus, not both"
    if a.nodes:
        ovs.append(f"compute.num_accelerators={a.nodes * pj.gpus_per_node(acc)}")
    elif a.gpus:
        ovs.append(f"compute.num_accelerators={a.gpus}")
    elif a.hw:
        current = pj.yaml_scalar(text, "num_accelerators")
        if current and current.isdigit() and int(current) % pj.gpus_per_node(acc):
            return [], acc, (f"workload.yaml asks for {current} accelerator(s), not a multiple of "
                             f"{pj.gpus_per_node(acc)} for {acc}: pass --nodes")
    for kv in a.param or []:
        if "=" not in kv or kv.startswith("="):
            return [], acc, f"--param must be name=value (got {kv!r})"
        ovs.append(f"parameters.{kv}")
    if a.timeout:
        ovs.append(f"timeout_minutes={a.timeout}")
    for kv in a.override or []:
        if "=" not in kv or kv.startswith("="):
            return [], acc, f"--override must be KEY=VALUE (got {kv!r})"
        ovs.append(kv)
    return ovs, acc, None


def _receipt(project: pj.Project, profile: str | None, run_id: str, info: dict) -> None:
    _p(f"receipt  {project.name} — {datetime.now(timezone.utc):%Y-%m-%d} (profile {profile or 'default'})")
    _p(f"  run {run_id} -> {info.get('status', '?')}")
    for key in ("dashboard_url", "mlflow_url"):
        if info.get(key):
            _p(f"  {key.split('_')[0]:9} {info[key]}")
    if info.get("termination_reason"):
        _p(f"  reason    {info['termination_reason']}")


def cmd_run(a) -> int:
    project = pj.load(a.name)
    rep, staged = preflight(project)
    if rep.errors:
        _p(f"check {project.name} failed:")
        rep.print()
        return 1
    text = staged.workload.read_text(encoding="utf-8")
    ovs, acc, oerr = _overrides(a, text)
    if oerr:
        return _err(oerr)
    if acc not in pj.CHEAP and not a.dry_run and not a.confirm_spend and not a.print_only:
        return _err(f"{acc or 'this accelerator'} costs real money: re-run with --confirm-spend "
                    "(or --dry-run to validate without submitting)")
    argv = aircli.argv("run", "--file", "workload.yaml", *(["--dry-run"] if a.dry_run else []),
                       *aircli.override_args(ovs), profile=a.profile, json_out=True)
    if a.print_only:
        _p(textio.cd_and(staged.dir, argv))
        return 0
    _p(f"submitting {project.name} ({acc}, staged {staged.files} files, {_size(staged.bytes)})"
       + (" [dry run]" if a.dry_run else ""))
    rc, data, err, raw = aircli.call_json(argv, cwd=str(staged.dir), timeout=900)
    if err or not data:
        msg = (err or {}).get("message") or raw[-600:] or f"exit {rc}"
        project_run = {"status": "SUBMIT_FAILED", "overrides": ovs, "dry_run": a.dry_run, "detail": msg[:300]}
        pj.record_run(project, project_run)
        return _err(f"submit failed: {_auth_hint(msg, a.profile)}")
    status, run_id = data.get("status", ""), data.get("run_id")
    pj.record_run(project, {"status": status, "run_id": run_id, "overrides": ovs, "dry_run": a.dry_run,
                            "profile": a.profile, "dashboard_url": data.get("dashboard_url")})
    if a.dry_run:
        _p(f"{status}: the workspace accepted the config; nothing was submitted")
        return 0 if status == "DRY_RUN_OK" else 1
    _p(f"submitted run {run_id} ({status})")
    if data.get("dashboard_url"):
        _p(f"  {data['dashboard_url']}")
    if not a.watch:
        _p(f"next: ./airlab logs {project.name}{_pflag(a.profile)}   ./airlab status {project.name}{_pflag(a.profile)}")
        return 0
    subprocess.call(aircli.argv("logs", str(run_id), profile=a.profile))
    return _status(project, str(run_id), a.profile)


def _auth_hint(msg: str, profile: str | None) -> str:
    """Append what to do when the CLI found no credentials (usually a missing -p)."""
    if "default credentials" not in msg and "default auth" not in msg:
        return msg
    if profile:
        return (f"{msg}\n  profile {profile!r} has no usable login: "
                f"databricks auth login --profile {profile}")
    return (f"{msg}\n  no profile was given and there is no DEFAULT one: pass -p <profile> "
            "(list them with `databricks auth profiles`; create one with "
            "`databricks auth login --host <workspace url> --profile <name>`)")


def _pflag(profile: str | None) -> str:
    return f" -p {profile}" if profile else ""


# ── job ───────────────────────────────────────────────────────────────────────────────────

def cmd_job(a) -> int:
    """Deploy the project and create (or reset) a Jobs job whose parameters are its widgets."""
    project = pj.load(a.name)
    rep, staged = preflight(project)
    if rep.errors:
        _p(f"check {project.name} failed:")
        rep.print()
        return 1
    if a.nodes and a.gpus:
        return _err("pass --nodes or --gpus, not both")
    text = staged.workload.read_text(encoding="utf-8")
    acc = a.hw or pj.yaml_scalar(text, "accelerator_type") or ""
    saved = jobs.saved_job(project)
    job_id = a.job_id if a.job_id is not None else (None if a.new else saved.get("job_id"))

    def make_plan(workspace_dir: str) -> jobs.Plan:
        return jobs.plan(
            project, staged, job_name=a.job_name or f"airlab-{project.name}", volume=a.volume,
            workspace_dir=workspace_dir, cluster_id=a.cluster_id or "", serverless=a.serverless,
            usage_policy_name=a.usage_policy_name or "", usage_policy_id=a.usage_policy_id or "",
            accelerator=acc, gpus=a.nodes * pj.gpus_per_node(acc) if a.nodes else a.gpus,
            timeout_minutes=a.timeout, jobs_environment_file=a.jobs_environment_file or "",
            notebook_path=a.notebook_path or "",
            mlflow_experiment_directory=a.mlflow_experiment_directory or "")

    workspace_dir = a.workspace_dir or saved.get("workspace_dir")
    if workspace_dir:
        plan = make_plan(workspace_dir)
    else:
        # Plan once with a placeholder so a bad input fails before the workspace is contacted.
        home = "/Workspace/Users/{}/.airlab/jobs/" + project.name
        plan = make_plan(home.format("<you>"))
        if not a.dry_run:
            plan = make_plan(home.format(jobs.current_user(a.profile)))
    for note in plan.notes:
        _p(f"  WARN  {note}")
    if a.dry_run:
        _p(json.dumps(plan.settings, indent=2))
        _p(f"dry run: nothing uploaded, no job {'reset' if job_id else 'created'}")
        return 0
    _p(f"deploying {project.name} ({staged.files} files, {_size(staged.bytes)})")
    jobs.deploy(plan, staged, a.profile, say=_p)
    reset = job_id is not None
    job_id = jobs.create_or_reset(plan, job_id, a.profile)
    jobs.save_job(project, {"job_id": job_id, "profile": a.profile, "volume": a.volume,
                            "workspace_dir": plan.workspace_dir, "job_name": plan.settings["name"]})
    _p(f"{'reset' if reset else 'created'} job {job_id} ({plan.settings['name']})")
    _p(f"  widgets as job parameters: {', '.join(plan.named) or '(none)'}")
    _p(f"next: {jobs.run_now_command(job_id, plan.named, a.profile)}")
    return 0


# ── status / logs / list ──────────────────────────────────────────────────────────────────

def _target(name_or_run: str) -> tuple[pj.Project | None, str | None]:
    if name_or_run.isdigit():
        return None, name_or_run
    project = pj.load(name_or_run)
    return project, pj.last_run_id(project)


def _status(project: pj.Project | None, run_id: str, profile: str | None) -> int:
    rc, data, err, raw = aircli.call_json(aircli.argv("get", run_id, profile=profile, json_out=True))
    if not data:
        return _err(f"couldn't read run {run_id}: {(err or {}).get('message') or raw[-300:]}")
    if project:
        _receipt(project, profile, run_id, data)
    else:
        _p(json.dumps(data, indent=2))
    return 0 if data.get("status") not in ("FAILED", "TIMEDOUT", "INTERNAL_ERROR", "CANCELED") else 1


def cmd_status(a) -> int:
    project, run_id = _target(a.target)
    if not run_id:
        return _err(f"no submitted run recorded for {a.target}: ./airlab run {a.target} ...")
    return _status(project, run_id, a.profile)


def cmd_logs(a) -> int:
    _project, run_id = _target(a.target)
    if not run_id:
        return _err(f"no submitted run recorded for {a.target}")
    return subprocess.call(aircli.argv("logs", run_id, "--node", str(a.node), profile=a.profile))


def cmd_list(a) -> int:
    projects = pj.list_projects()
    if not projects:
        _p(f"no projects under {pj.projects_root()}: ./airlab init <name> --from <notebook.py>")
        return 0
    for p in projects:
        last = next((r for r in reversed(pj.runs(p)) if not r.get("dry_run")), None)
        when = f"last run {last.get('run_id') or '-'} {last.get('status')} {last.get('at')}" if last else "never run"
        _p(f"{p.name:24} {p.notebook:36} {p.launcher:8} {when}")
    return 0


# ── parser ────────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="airlab", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def profile(p):
        p.add_argument("-p", "--profile", help="~/.databrickscfg profile")

    p = sub.add_parser("init", help="scaffold a project from a notebook")
    p.add_argument("name")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--from", dest="from_file", metavar="NOTEBOOK.py",
                     help="Databricks source export (Workspace: ⋮ > Export > Source file)")
    src.add_argument("--from-workspace", metavar="WORKSPACE_PATH",
                     help="export this workspace notebook (needs -p)")
    p.add_argument("--hw", default="GPU_1xA10", help="accelerator type (default GPU_1xA10)")
    p.add_argument("--nodes", type=int, default=1)
    p.add_argument("--launcher", choices=pj.LAUNCHERS, default="python",
                   help="torchrun for multi-GPU / multi-node notebooks written for torch.distributed")
    p.add_argument("--timeout", type=int, default=60, help="timeout_minutes (default 60)")
    p.add_argument("--force", action="store_true", help="re-import the notebook into an existing project")
    profile(p)
    p.set_defaults(fn=cmd_init)

    p = sub.add_parser("deps", help="vendor packages the base environment doesn't ship")
    p.add_argument("name")
    p.add_argument("--index-url", help="package index the laptop can reach (or $AIRLAB_INDEX_URL)")
    p.add_argument("--find-links", action="append", metavar="DIR", help="directory of wheels (repeatable)")
    p.add_argument("--from-volume", metavar="/Volumes/...", help="copy a wheelhouse down from a volume first")
    p.add_argument("--tool", choices=("uv", "pip"), help="resolver/installer (default: uv if on PATH)")
    p.add_argument("--save", action="store_true", help="remember --index-url/--find-links in airlab.json")
    profile(p)
    p.set_defaults(fn=cmd_deps)

    p = sub.add_parser("check", help="preflight; with -p also a remote dry run")
    p.add_argument("name")
    profile(p)
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("run", help="stage and submit")
    p.add_argument("name")
    profile(p)
    p.add_argument("--hw", help="override compute.accelerator_type")
    p.add_argument("--nodes", type=int, help="nodes (num_accelerators = nodes x GPUs per node)")
    p.add_argument("--gpus", type=int, help="total accelerators (num_accelerators)")
    p.add_argument("--param", action="append", metavar="NAME=VALUE", help="widget value (repeatable)")
    p.add_argument("--timeout", type=int, help="override timeout_minutes")
    p.add_argument("-o", "--override", action="append", metavar="KEY=VALUE",
                   help="any workload field, passed to air run --override (repeatable)")
    p.add_argument("--confirm-spend", action="store_true", help="required for anything but GPU_1xA10")
    p.add_argument("--dry-run", action="store_true", help="validate in the workspace, don't submit")
    p.add_argument("--watch", action="store_true", help="follow logs, then print the receipt")
    p.add_argument("--print-only", action="store_true", help="print the submit command, run nothing")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("job", help="create/reset a Jobs job whose parameters are the widgets")
    p.add_argument("name")
    profile(p)
    p.add_argument("--volume", required=True, metavar="/Volumes/c/s/v[/dir]",
                   help="where the code archive and environment spec are uploaded")
    compute = p.add_mutually_exclusive_group(required=True)
    compute.add_argument("--cluster-id", help="classic cluster that runs the launcher notebook")
    compute.add_argument("--serverless", action="store_true",
                         help="run the launcher notebook on serverless (needs --usage-policy-id)")
    p.add_argument("--usage-policy-name", help="default: usage_policy_name in workload.yaml")
    p.add_argument("--usage-policy-id")
    p.add_argument("--job-name", help="default airlab-<name>")
    p.add_argument("--job-id", type=int, help="reset this job (default: the one airlab created before)")
    p.add_argument("--new", action="store_true", help="create a new job even if one is remembered")
    p.add_argument("--workspace-dir", metavar="/Workspace/...",
                   help="default /Workspace/Users/<you>/.airlab/jobs/<name>")
    p.add_argument("--mlflow-experiment-directory", metavar="/Workspace/...",
                   help="parent of the MLflow experiment (default: the workspace dir)")
    p.add_argument("--jobs-environment-file", metavar="/Volumes/...",
                   help="a wheelhouse build's jobs-environment.json instead of the plain base env")
    p.add_argument("--notebook-path", metavar="/Workspace/...",
                   help="an already deployed run_ai_runtime_job notebook (default: deploy one)")
    p.add_argument("--hw", help="override compute.accelerator_type")
    p.add_argument("--nodes", type=int, help="nodes (accelerator_count = nodes x GPUs per node)")
    p.add_argument("--gpus", type=int, help="total accelerators")
    p.add_argument("--timeout", type=int, help="override timeout_minutes")
    p.add_argument("--dry-run", action="store_true", help="print the job settings, change nothing")
    p.set_defaults(fn=cmd_job)

    p = sub.add_parser("status", help="run state + receipt")
    p.add_argument("target", metavar="NAME|RUN_ID")
    profile(p)
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("logs", help="stream or fetch logs")
    p.add_argument("target", metavar="NAME|RUN_ID")
    p.add_argument("--node", type=int, default=0)
    profile(p)
    p.set_defaults(fn=cmd_logs)

    p = sub.add_parser("list", help="projects and their last run")
    p.set_defaults(fn=cmd_list)
    return ap


def main(argv: list[str] | None = None) -> int:
    textio.tolerant_console()
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except (pj.ProjectError, deps.DepsError, jobs.JobError) as e:
        return _err(str(e))
    except KeyboardInterrupt:
        return 130
