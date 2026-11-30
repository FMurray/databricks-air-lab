"""Vendor a project's Python packages for AI Runtime: only what the base environment lacks.

1. Resolve requirements.txt for the AIR container (linux x86_64, CPython 3.12) with the base
   environment's exact pins as constraints, so shared packages resolve to the versions already
   there and a conflict with the base fails here, on the laptop, instead of at run time.
2. Keep the delta: resolved packages missing from the base or pinned differently.
3. Install only the delta, unpacked, into <project>/vendor/ (--target --no-deps).

vendor/ rides the code snapshot and is put first on PYTHONPATH by the entrypoint. That is the one
vendoring method with a receipt in this repo (vendored-wheels variant A, run 846540776169482);
.whl paths in environment.dependencies and volume wheelhouses are unverified.

The base profile is the captured env v5 freeze (433 pins, see PROFILE_DIR/target_env.json).
Package source, required (PyPI is assumed unreachable): --index-url for a mirror the laptop can
reach, and/or --find-links for a directory of wheels (carried in, or copied down from a
classic-cluster wheelhouse build). Tool: uv if on PATH, else `python -m pip` (>= 22.2). Stdlib only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from . import textio

REPO = Path(__file__).resolve().parents[2]
PROFILE_DIR = REPO / "experiments/env-flexibility/vendored-wheels/orchestrated/profiles/databricks_ai_v5"
MANIFEST = ".airlab-vendor.json"

_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)(\[[^\]]*\])?\s*==\s*([^\s;\\#]+)")


class DepsError(RuntimeError):
    pass


def canonical(name: str) -> str:
    """PEP 503 normalized project name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_pinned(text: str) -> dict[str, tuple[str, str]]:
    """{canonical: (name, version)} from `name==version` lines (locks, freezes, constraints)."""
    out: dict[str, tuple[str, str]] = {}
    for line in text.splitlines():
        m = _NAME.match(line)
        if m:
            out[canonical(m.group(1))] = (m.group(1), m.group(3))
    return out


@dataclass
class Profile:
    name: str
    constraints: Path
    pins: dict[str, tuple[str, str]]
    python_version: str      # "3.12"
    platforms: list[str]     # pip --platform tags, most specific first
    uv_platform: str         # uv --python-platform, e.g. x86_64-manylinux_2_39
    abi: str                 # cp312


def load_profile(profile_dir: Path = PROFILE_DIR) -> Profile:
    meta = json.loads((profile_dir / "target_env.json").read_text(encoding="utf-8"))
    constraints = profile_dir / "constraints.txt"
    platforms = list(meta["platforms"])
    m = re.match(r"manylinux_(\d+)_(\d+)_(x86_64|aarch64)$", platforms[0])
    if not m:
        raise DepsError(f"unexpected platform tag in {profile_dir}: {platforms[0]}")
    full = meta["python_full"].split(".")
    return Profile(
        name=meta.get("air_environment", profile_dir.name),
        constraints=constraints,
        pins=parse_pinned(constraints.read_text(encoding="utf-8")),
        python_version=f"{full[0]}.{full[1]}",
        platforms=platforms,
        uv_platform=f"{m.group(3)}-manylinux_{m.group(1)}_{m.group(2)}",
        abi=meta.get("abi", "cp" + "".join(full[:2])),
    )


@dataclass
class Source:
    index_url: str | None = None
    find_links: list[str] | None = None

    def args(self) -> list[str]:
        out: list[str] = []
        if self.index_url:
            out += ["--index-url", self.index_url]
        elif self.find_links:
            out.append("--no-index")
        for d in self.find_links or []:
            out += ["--find-links", d]
        return out

    def describe(self) -> str:
        """For manifests and output: the index without credentials, plus find-links dirs."""
        parts = []
        if self.index_url:
            u = urlsplit(self.index_url)
            host = u.hostname or ""
            if u.port:
                host += f":{u.port}"
            parts.append("index " + urlunsplit((u.scheme, host, u.path, "", "")))
        parts += [f"find-links {d}" for d in self.find_links or []]
        return ", ".join(parts) or "none"


def pick_tool(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    return "uv" if shutil.which("uv") else "pip"


def _platform_args(tool: str, profile: Profile) -> list[str]:
    if tool == "uv":
        return ["--python-platform", profile.uv_platform, "--python-version", profile.python_version,
                "--only-binary", ":all:"]
    out = ["--only-binary=:all:", "--python-version", profile.python_version,
           "--implementation", "cp", "--abi", profile.abi]
    for p in profile.platforms:
        out += ["--platform", p]
    return out


def _run(cmd: list[str], what: str) -> subprocess.CompletedProcess:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    except FileNotFoundError as e:
        raise DepsError(f"{what}: {cmd[0]} not found ({e})") from e
    if r.returncode != 0:
        tail = "\n".join((r.stderr or r.stdout).strip().splitlines()[-15:])
        raise DepsError(f"{what} failed (exit {r.returncode}):\n{tail}")
    return r


def resolve_cmd(tool: str, requirements: Path, profile: Profile, source: Source,
                out: Path) -> list[str]:
    if tool == "uv":
        return ["uv", "pip", "compile", str(requirements), "--constraint", str(profile.constraints),
                *_platform_args(tool, profile), "--no-header", "--no-annotate", "--quiet",
                "-o", str(out), *source.args()]
    return [sys.executable, "-m", "pip", "install", "--dry-run", "--ignore-installed", "--quiet",
            "--report", str(out), "--target", str(out.parent / "pip-dry-run-target"),
            *_platform_args(tool, profile), "-r", str(requirements), "-c", str(profile.constraints),
            *source.args()]


def install_cmd(tool: str, specs: list[str], vendor: Path, profile: Profile,
                source: Source) -> list[str]:
    if tool == "uv":
        return ["uv", "pip", "install", "--target", str(vendor), "--no-deps", "--quiet",
                *_platform_args(tool, profile), *source.args(), *specs]
    return [sys.executable, "-m", "pip", "install", "--target", str(vendor), "--no-deps", "--quiet",
            *_platform_args(tool, profile), *source.args(), *specs]


def cache_root() -> Path:
    return Path(os.environ.get("AIRLAB_CACHE_DIR", Path.home() / ".air-lab" / "cache"))


def write_stub_wheel(directory: Path, name: str, version: str) -> Path:
    """A metadata-only wheel (no code, no dependencies) standing in for a base-environment package."""
    dist = re.sub(r"[-_.]+", "_", name)
    ver = version.replace("-", "_")
    info = f"{dist}-{ver}.dist-info"
    path = directory / f"{dist}-{ver}-py3-none-any.whl"
    files = {
        f"{info}/METADATA": (f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
                             "Summary: airlab stub for a package the AIR base environment already ships; "
                             "used only for resolution, never installed\n"),
        f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: airlab\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    with zipfile.ZipFile(path, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
        z.writestr(f"{info}/RECORD", "".join(f"{k},,\n" for k in files) + f"{info}/RECORD,,\n")
    return path


def stub_wheelhouse(profile: Profile) -> Path:
    """Directory of stub wheels, one per base pin; cached per constraints file content.

    Base packages are already installed in the container, so resolution only needs their versions.
    Without stubs, a base pin with no downloadable wheel for the target platform (e.g. psutil==5.9.0,
    or torch==2.9.0+cu129, which public indexes don't carry) makes anything depending on it
    unresolvable under --only-binary."""
    digest = hashlib.sha256(profile.constraints.read_bytes()).hexdigest()[:12]
    d = cache_root() / "stubs" / f"{profile.name}-{digest}"
    if (d / ".complete").is_file():
        return d
    tmp = d.parent / (d.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for name, version in profile.pins.values():
        write_stub_wheel(tmp, name, version)
    textio.write((tmp / ".complete"), "")
    if d.exists():
        shutil.rmtree(d)
    tmp.rename(d)
    return d


def resolve(requirements: Path, profile: Profile, source: Source, tool: str,
            workdir: Path) -> dict[str, tuple[str, str]]:
    """Full closure for the container platform, as {canonical: (name, version)}.

    Base packages resolve from stub wheels (stub_wheelhouse); everything else from `source`."""
    workdir.mkdir(parents=True, exist_ok=True)
    source = Source(index_url=source.index_url,
                    find_links=[*(source.find_links or []), str(stub_wheelhouse(profile))])
    if tool == "uv":
        out = workdir / "resolved.txt"
        _run(resolve_cmd(tool, requirements, profile, source, out), "resolving requirements (uv)")
        return parse_pinned(out.read_text(encoding="utf-8"))
    out = workdir / "pip-report.json"
    _run(resolve_cmd(tool, requirements, profile, source, out), "resolving requirements (pip >= 22.2)")
    report = json.loads(out.read_text(encoding="utf-8"))
    resolved = {}
    for item in report.get("install", []):
        md = item.get("metadata", {})
        resolved[canonical(md["name"])] = (md["name"], md["version"])
    textio.write(workdir / "resolved.txt",
        "".join(f"{n}=={v}\n" for n, v in sorted(resolved.values(), key=lambda x: canonical(x[0]))))
    return resolved


def delta(resolved: dict[str, tuple[str, str]],
          pins: dict[str, tuple[str, str]]) -> list[tuple[str, str]]:
    """Resolved packages the base environment doesn't have at that version, sorted by name."""
    out = [(name, ver) for key, (name, ver) in resolved.items()
           if key not in pins or pins[key][1] != ver]
    return sorted(out, key=lambda x: canonical(x[0]))


_REQ_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def base_pin_hints(requirements: list[str], profile: Profile) -> list[str]:
    """For a failed resolve: which requirements the base environment already pins, and at what."""
    hints = []
    for req in requirements:
        m = _REQ_NAME.match(req)
        if not m:
            continue
        pin = profile.pins.get(canonical(m.group(1)))
        if pin:
            hints.append(f"hint: the {profile.name} base already ships {pin[0]}=={pin[1]}; "
                         f"requirements.txt asks for `{req}`. Use the base version (drop the line or "
                         "match the pin): vendoring a different one would shadow the base's copy.")
    return hints


def requirement_lines(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")]


@dataclass
class VendorResult:
    resolved: int
    in_base: int
    vendored: list[tuple[str, str]]
    bytes: int
    tool: str
    source: str


def vendor_dir_size(vendor: Path) -> int:
    return sum(p.stat().st_size for p in vendor.rglob("*") if p.is_file() and not p.is_symlink())


def vendor(project_dir: Path, source: Source, tool: str | None = None,
           profile: Profile | None = None) -> VendorResult:
    """Resolve, compute the delta and (re)build <project>/vendor/. Writes .airlab/{resolved,delta}.txt."""
    profile = profile or load_profile()
    tool = pick_tool(tool)
    reqs = project_dir / "requirements.txt"
    state = project_dir / ".airlab"
    vendor_path = project_dir / "vendor"
    if not requirement_lines(reqs):
        if vendor_path.exists():
            shutil.rmtree(vendor_path)
        vendor_path.mkdir()
        _write_manifest(vendor_path, profile, [], tool, source)
        return VendorResult(0, 0, [], 0, tool, source.describe())
    if not (source.index_url or source.find_links):
        raise DepsError("no package source: pass --index-url <mirror> and/or --find-links <wheel dir> "
                        "(airlab never falls back to public PyPI)")
    with tempfile.TemporaryDirectory(prefix="airlab-deps-") as tmp:
        try:
            resolved = resolve(reqs, profile, source, tool, Path(tmp))
        except DepsError as e:
            hints = base_pin_hints(requirement_lines(reqs), profile)
            raise DepsError(str(e) + ("\n" + "\n".join(hints) if hints else "")) from e
        state.mkdir(exist_ok=True)
        shutil.copy(Path(tmp) / "resolved.txt", state / "resolved.txt")
    todo = delta(resolved, profile.pins)
    textio.write((state / "delta.txt"), "".join(f"{n}=={v}\n" for n, v in todo))
    staging = project_dir / ".airlab" / "vendor.new"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    if todo:
        _run(install_cmd(tool, [f"{n}=={v}" for n, v in todo], staging, profile, source),
             "installing the delta into vendor/")
    _write_manifest(staging, profile, todo, tool, source)
    if vendor_path.exists():
        shutil.rmtree(vendor_path)
    staging.rename(vendor_path)
    return VendorResult(len(resolved), len(resolved) - len(todo), todo, vendor_dir_size(vendor_path),
                        tool, source.describe())


def _write_manifest(vendor_path: Path, profile: Profile, todo: list[tuple[str, str]], tool: str,
                    source: Source) -> None:
    textio.write(vendor_path / MANIFEST, json.dumps({
        "profile": profile.name,
        "python": profile.python_version,
        "platform": profile.platforms[0],
        "packages": [f"{n}=={v}" for n, v in todo],
        "tool": tool,
        "source": source.describe(),
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }, indent=2) + "\n")


def read_manifest(vendor_path: Path) -> dict | None:
    try:
        return json.loads((vendor_path / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def missing_from_vendor(vendor_path: Path, packages: list[str]) -> list[str]:
    """Packages (`name==version`) with no matching *.dist-info directory in vendor/."""
    have = set()
    if vendor_path.is_dir():
        for d in vendor_path.glob("*.dist-info"):
            name, _, ver = d.name[: -len(".dist-info")].rpartition("-")
            have.add((canonical(name), ver))
    missing = []
    for spec in packages:
        name, _, ver = spec.partition("==")
        if (canonical(name), ver) not in have:
            missing.append(spec)
    return missing


def pull_volume(volume_path: str, dest: Path, profile_name: str | None) -> Path:
    """Copy a wheelhouse directory down from a UC volume (e.g. a classic-cluster build's output)."""
    if not volume_path.startswith("/Volumes/"):
        raise DepsError(f"--from-volume must start with /Volumes/ (got {volume_path})")
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["databricks", "fs", "cp", "-r", "--overwrite", "dbfs:" + volume_path.rstrip("/"), str(dest)]
    if profile_name:
        cmd += ["-p", profile_name]
    _run(cmd, f"copying {volume_path} down")
    if not any(dest.rglob("*.whl")):
        raise DepsError(f"no .whl files under {volume_path}")
    return dest


def env_index_url() -> str | None:
    return os.environ.get("AIRLAB_INDEX_URL") or None
