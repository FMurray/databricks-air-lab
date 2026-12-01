"""airlab tests: stdlib unittest, no workspace needed.

    python3 -m unittest discover -s utils/airlab/tests -t .      (Python >= 3.8)

Fake `air` / `databricks` executables stand in for the AIR CLI; vendoring runs `uv` offline against
hand-built wheels (skipped when uv isn't on PATH).
"""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
import zipfile
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest import mock

from utils.airlab import aircli, cli, deps, jobs, textio
from utils.airlab import notebook as nb
from utils.airlab import project as pj
from utils.airlab.runtime import airlab_runtime as rt

NOTEBOOK = textwrap.dedent('''\
    # Databricks notebook source
    # MAGIC %md
    # MAGIC # Fine-tune
    # MAGIC Trains a small model.

    # COMMAND ----------

    # MAGIC %pip install -q peft==0.13.2 \\
    # MAGIC   "trl>=0.11" --index-url https://example.invalid/simple

    # COMMAND ----------

    # DBTITLE 1,Parameters
    dbutils.widgets.text("lr", "2e-4")
    dbutils.widgets.dropdown("mode", "fast", ["fast", "slow"])
    lr = float(dbutils.widgets.get("lr"))
    mode = dbutils.widgets.get("mode")
    token = dbutils.secrets.get("ml", "hf-token")

    # COMMAND ----------

    import fakepkg
    print(f"RESULT lr={lr} mode={mode} token={token} fake={fakepkg.VALUE}")
    display({"lr": lr})  # prints instead of rendering

    # COMMAND ----------

    dbutils.notebook.exit("done")
    ''')

BAD_CELLS = textwrap.dedent('''\
    # Databricks notebook source
    # MAGIC %run ./helpers

    # COMMAND ----------

    # MAGIC %sql SELECT 1

    # COMMAND ----------

    files = dbutils.fs.ls("/Volumes/x")
    df = spark.read.table("t")
    epochs = int(dbutils.widgets.get("epochs"))

    # COMMAND ----------

    # MAGIC %sh
    # MAGIC nvidia-smi
    ''')


class Env(unittest.TestCase):
    """Temp projects/build roots and a forced AIR CLI flavor per test."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="airlab-test-"))
        self.env = mock.patch.dict(os.environ, {
            "AIRLAB_PROJECTS": str(self.tmp / "projects"),
            "AIRLAB_BUILD_DIR": str(self.tmp / "build"),
            "AIRLAB_CACHE_DIR": str(self.tmp / "cache"),
            "AIR_LAB_CONFIG": str(self.tmp / "config.json"),
        })
        self.env.start()
        aircli.reset()

    def tearDown(self) -> None:
        self.env.stop()
        aircli.reset()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def use_air(self, value: str) -> None:
        os.environ["AIRLAB_AIR"] = value
        aircli.reset()

    def notebook_file(self, text: str = NOTEBOOK, name: str = "finetune.py") -> Path:
        p = self.tmp / name
        p.write_text(text)
        return p

    def cli(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = cli.main(list(args))
        return rc, out.getvalue(), err.getvalue()


# ── aircli ───────────────────────────────────────────────────────────────────────────────

class AirCliTest(Env):
    def test_databricks_spelling(self):
        self.use_air("databricks")
        exe = aircli.flavor()[1]
        self.assertEqual(aircli.argv("get", "42", profile="p", json_out=True),
                         [exe, "air", "get", "42", "-o", "json", "-p", "p"])
        self.assertEqual(aircli.argv("list"), [exe, "air", "list"])
        self.assertEqual(aircli.override_args(["a=1", "b=2"]),
                         ["--override", "a=1", "--override", "b=2"])

    def test_standalone_spelling(self):
        self.use_air("air")
        self.assertEqual(aircli.argv("get", "42", profile="p", json_out=True),
                         ["air", "--json", "-p", "p", "get", "run", "42"])
        self.assertEqual(aircli.argv("list", profile="p"), ["air", "-p", "p", "list", "runs"])
        self.assertEqual(aircli.override_args(["a=1", "b=2"]), ["--override", "a=1", "b=2"])
        self.assertEqual(aircli.override_args([]), [])

    def test_envelope_parsing(self):
        pre = '[INFO] Using Profile: x\n{"v": 1, "ts": "t", "data": {"run_id": "7"}}\n'
        self.assertEqual(aircli.parse_envelope(pre)["data"]["run_id"], "7")
        pretty = 'noise {not json}\n' + json.dumps({"v": 1, "data": {"status": "PENDING"}}, indent=2)
        self.assertEqual(aircli.parse_envelope(pretty)["data"]["status"], "PENDING")
        err = json.dumps({"v": 1, "error": {"code": "X", "message": "bad"}}, indent=4)
        self.assertEqual(aircli.parse_envelope(err)["error"]["message"], "bad")
        self.assertIsNone(aircli.parse_envelope('{"other": 1} plain text'))

    def test_missing_binary(self):
        rc, data, err, raw = aircli.call_json([str(self.tmp / "nope"), "air", "list"])
        self.assertEqual((rc, data, err), (127, None, None))
        self.assertIn("not found", raw)

    def test_uat_core_uses_adapter(self):
        from utils.verification import uat_core
        item = {"name": "x", "file": "workloads/x.yaml", "overrides": ["compute.num_accelerators=2"]}
        self.use_air("air")
        self.assertEqual(uat_core.air_cmd(item, "p", True),
                         ["air", "-p", "p", "run", "--file", "workloads/x.yaml", "--dry-run",
                          "--override", "compute.num_accelerators=2"])
        self.assertEqual(uat_core.logs_cmd("9", "p"), ["air", "-p", "p", "logs", "9", "--node", "0"])
        self.use_air("databricks")
        cmd = uat_core.air_cmd(item, None, False, extra_overrides=["usage_policy_name=team a"])
        self.assertEqual(cmd[1:], ["air", "run", "--file", "workloads/x.yaml",
                                   "--override", "compute.num_accelerators=2",
                                   "--override", "usage_policy_name=team a"])


# ── notebook conversion ──────────────────────────────────────────────────────────────────

class ConvertTest(unittest.TestCase):
    def test_good_notebook(self):
        conv = nb.convert(NOTEBOOK, "finetune.py")
        self.assertTrue(conv.is_notebook)
        self.assertEqual(conv.cells, 5)
        self.assertEqual(conv.requirements, ["peft==0.13.2", "trl>=0.11"])
        self.assertEqual(conv.params, {"lr": "2e-4", "mode": "fast"})
        self.assertEqual(conv.secrets, {"AIRLAB_SECRET__ML_HF_TOKEN": "ml/hf-token"})
        self.assertEqual(conv.errors, [])
        msgs = [f.message for f in conv.findings]
        self.assertTrue(any("--index-url" in m for m in msgs))
        self.assertTrue(any("display()" in m for m in msgs))
        compile(conv.script, "main.py", "exec")
        self.assertIn("from airlab_runtime import dbutils", conv.script)
        self.assertIn("# ---- cell 3 (notebook line 14) ----", conv.script)   # after the DBTITLE line
        self.assertNotIn("DBTITLE", conv.script)
        self.assertNotIn("%pip", conv.script.replace("# %pip", ""))

    def test_unsupported_constructs(self):
        conv = nb.convert(BAD_CELLS, "bad.py")
        errors = {f.line: f.message for f in conv.errors}
        self.assertIn(2, errors)            # %run
        self.assertIn("%sql", errors[6])     # %sql cell
        self.assertTrue(any("dbutils.fs" in m for m in errors.values()))
        warns = [f.message for f in conv.findings if f.severity == nb.WARN]
        self.assertTrue(any("spark" in m for m in warns))
        self.assertTrue(any("'epochs'" in m for m in warns))
        self.assertTrue(any("%sh" in m for m in warns))
        self.assertIn("_airlab_sh('nvidia-smi')", conv.script)
        compile(conv.script, "main.py", "exec")

    def test_non_python_and_spark_only(self):
        sql = nb.convert("-- Databricks notebook source\nSELECT 1\n", "q.sql")
        self.assertEqual([f.severity for f in sql.findings], [nb.ERROR])
        self.assertIn("SQL notebook", sql.findings[0].message)
        spark_only = nb.convert("# Databricks notebook source\ndf = spark.table('t')\ndisplay(df)\n")
        self.assertTrue(any(f.line == 0 and "Spark/SQL job" in f.message for f in spark_only.findings))
        gpu = nb.convert("# Databricks notebook source\nimport torch\ndf = spark.table('t')\n")
        self.assertFalse(any("Spark/SQL job" in f.message for f in gpu.findings))

    def test_restart_and_context_do_not_block(self):
        text = textwrap.dedent('''\
            # Databricks notebook source
            # MAGIC %pip install emoji
            # MAGIC %restart_python

            # COMMAND ----------

            # MAGIC %restart_python

            # COMMAND ----------

            dbutils.library.restartPython()
            here = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
            print("HERE", here)
            ''')
        conv = nb.convert(text, "src/nb.py")
        self.assertEqual(conv.errors, [])
        self.assertEqual(conv.requirements, ["emoji"])
        self.assertIn("# dropped: %restart_python", conv.script)
        self.assertIn("_airlab_notebook('src/nb.py')", conv.script)
        self.assertTrue(any("%restart_python is skipped" in f.message for f in conv.findings))
        self.assertTrue(any("only notebookPath() works" in f.message and f.severity == nb.WARN
                            for f in conv.findings))
        # Run the generated script beside the shim, the way the staged directory lays it out.
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy2(pj.RUNTIME, tmp)
            Path(tmp, "main.py").write_text(conv.script)
            r = subprocess.run([sys.executable, "main.py"], cwd=tmp, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("HERE " + os.path.join(os.path.realpath(tmp), "src", "nb"), r.stdout.replace(tmp, os.path.realpath(tmp)))

    def test_plain_script(self):
        conv = nb.convert("print('hi')\n", "train.py")
        self.assertFalse(conv.is_notebook)
        self.assertEqual(conv.script, "print('hi')\n")

    def test_secret_env_name_is_shared(self):
        self.assertEqual(rt.secret_env_name("ml", "hf-token"), "AIRLAB_SECRET__ML_HF_TOKEN")


class RuntimeShimTest(unittest.TestCase):
    def test_widgets_params_and_types(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write('lr: "3e-4"\nepochs: 5\nflag: true\n')
        try:
            with mock.patch.dict(os.environ, {"HYPERPARAMETERS_PATH": f.name}):
                d = rt.DBUtils()
                d.widgets.text("lr", "2e-4")
                d.widgets.text("other", "x")
                self.assertEqual(d.widgets.get("lr"), "3e-4")
                self.assertEqual(d.widgets.get("epochs"), "5")
                self.assertEqual(d.widgets.get("flag"), "true")
                self.assertEqual(d.widgets.get("other"), "x")
                self.assertIsNone(d.widgets.getArgument("missing"))
                with self.assertRaises(ValueError):
                    d.widgets.get("missing")
                with self.assertRaises(NotImplementedError):
                    d.fs.ls("/")
        finally:
            os.unlink(f.name)

    def test_flat_yaml_fallback(self):
        self.assertEqual(rt._flat_yaml('a: "1"\n# c\nb: two\n  nested: x\n'), {"a": "1", "b": "two"})

    def test_notebook_context_path(self):
        rt._airlab_notebook("src/train/finetune.py")
        try:
            d = rt.DBUtils()
            path = d.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
            base = os.path.dirname(os.path.abspath(rt.__file__))
            self.assertEqual(path, os.path.join(base, "src", "train", "finetune"))
            self.assertEqual(os.path.dirname(path), os.path.join(base, "src", "train"))
            self.assertEqual(d.entry_point.getDbutils().notebook().getContext().notebookPath().get(), path)
            # The usual idiom for reaching the file system keeps working.
            self.assertEqual("/Workspace" + path, str(path))
            self.assertEqual(os.path.dirname("/Workspace" + path), os.path.join(base, "src", "train"))
            self.assertEqual("prefix-" + path, "prefix-" + str(path))
            with self.assertRaises(NotImplementedError):
                d.notebook.entry_point.getDbutils().notebook().getContext().userName()
        finally:
            rt._airlab_notebook("notebook")

    def test_json_parameters_without_pyyaml(self):
        # The Jobs launcher writes hyperparameters.yaml as indented JSON.
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write(json.dumps({"lr": "5e-4", "layers": [64, 32]}, indent=2))
        try:
            with mock.patch.dict(sys.modules, {"yaml": None}):   # import yaml -> ImportError
                self.assertEqual(rt.load_params(f.name), {"lr": "5e-4", "layers": [64, 32]})
        finally:
            os.unlink(f.name)


# ── project / staging / snapshot ─────────────────────────────────────────────────────────

class ProjectTest(Env):
    def test_init_files(self):
        project, conv = pj.init("ft-1", self.notebook_file())
        text = project.workload.read_text()
        self.assertEqual(pj.yaml_scalar(text, "version"), "5")
        self.assertEqual(pj.yaml_scalar(text, "root_path"), ".")
        self.assertEqual(pj.yaml_scalar(text, "accelerator_type"), "GPU_1xA10")
        self.assertEqual(pj.yaml_block_keys(text, "parameters"), ["lr", "mode"])
        self.assertEqual(pj.yaml_block_keys(text, "secrets"), ["AIRLAB_SECRET__ML_HF_TOKEN"])
        self.assertIn("peft==0.13.2", (project.dir / "requirements.txt").read_text())
        self.assertEqual((project.dir / ".gitignore").read_text(), "vendor/\n.airlab/\n")
        self.assertEqual(pj.load("ft-1").notebook, "src/finetune.py")
        with self.assertRaises(pj.ProjectError):
            pj.init("ft-1", self.notebook_file())          # exists
        project2, _ = pj.init("ft-1", self.notebook_file(), force=True)
        self.assertEqual(project2.workload.read_text(), text)  # --force keeps workload.yaml

    def test_init_rejects(self):
        with self.assertRaises(pj.ProjectError):
            pj.init("bad name", self.notebook_file())
        with self.assertRaises(pj.ProjectError):
            pj.init("x", self.notebook_file("{}", "nb.ipynb"))
        with self.assertRaisesRegex(pj.ProjectError, r"(?s)SQL notebook.*workspace import"):
            pj.init("x", self.notebook_file("-- Databricks notebook source\nSELECT 1\n", "q.sql"))
        project, _ = pj.init("multi", self.notebook_file(), accelerator="GPU_8xH100", nodes=2,
                             launcher="torchrun")
        self.assertEqual(pj.yaml_scalar(project.workload.read_text(), "num_accelerators"), "16")
        self.assertIn("torch.distributed.run", pj.entry_script(project))

    def _project_with_vendor(self) -> pj.Project:
        project, _ = pj.init("ft", self.notebook_file())
        pkg = project.dir / "vendor" / "fakepkg"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("VALUE = 'vendored'\n")
        return project

    def test_stage_keeps_gitignored_vendor(self):
        project = self._project_with_vendor()
        staged = pj.stage(project)
        self.assertFalse(str(staged.dir).startswith(str(pj.REPO)))
        for f in ("main.py", "airlab_runtime.py", pj.ENTRY, "workload.yaml",
                  "src/finetune.py", "vendor/fakepkg/__init__.py"):
            self.assertTrue((staged.dir / f).is_file(), f)
        self.assertFalse((staged.dir / ".gitignore").exists())
        if shutil.which("git"):
            dropped, _note = pj.dropped_from_snapshot(staged)
            self.assertEqual(dropped, [])
            (staged.dir / ".gitignore").write_text("vendor/\n")   # what staging must avoid
            dropped, _note = pj.dropped_from_snapshot(staged)
            self.assertIn("vendor/fakepkg/__init__.py", dropped)

    def test_entrypoint_runs_converted_notebook(self):
        project = self._project_with_vendor()
        staged = pj.stage(project)
        params = self.tmp / "hyperparameters.yaml"
        params.write_text('lr: "1e-3"\n')
        bindir = self.tmp / "bin"            # make `python3` this interpreter (the AIR image's
        bindir.mkdir()                       # python is absent here, so the entry falls back)
        (bindir / "python3").symlink_to(sys.executable)
        env = dict(os.environ, CODE_SOURCE_PATH=str(staged.dir), HYPERPARAMETERS_PATH=str(params),
                   AIRLAB_SECRET__ML_HF_TOKEN="s3cret", PATH=f"{bindir}:{os.environ['PATH']}")
        env.pop("PYTHONPATH", None)
        r = subprocess.run(["bash", str(staged.dir / pj.ENTRY)], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("AIRLAB_START project=ft", r.stdout)
        self.assertIn("RESULT lr=0.001 mode=fast token=s3cret fake=vendored", r.stdout)
        self.assertIn("{'lr': 0.001}", r.stdout)
        self.assertIn(f"{rt.EXIT_SENTINEL} done", r.stdout)


# ── deps ─────────────────────────────────────────────────────────────────────────────────

def make_wheel(directory: Path, name: str, version: str, requires: list[str] = ()) -> Path:
    """A minimal valid pure-Python wheel."""
    dist = name.replace("-", "_")
    path = directory / f"{dist}-{version}-py3-none-any.whl"
    meta = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n" + \
        "".join(f"Requires-Dist: {r}\n" for r in requires)
    files = {
        f"{dist}/__init__.py": f"VERSION = {version!r}\n",
        f"{dist}-{version}.dist-info/METADATA": meta,
        f"{dist}-{version}.dist-info/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    record = "".join(f"{k},,\n" for k in files) + f"{dist}-{version}.dist-info/RECORD,,\n"
    with zipfile.ZipFile(path, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
        z.writestr(f"{dist}-{version}.dist-info/RECORD", record)
    return path


class DepsTest(Env):
    def test_parse_and_delta(self):
        pins = deps.parse_pinned("# c\nabsl-py==2.3.1\nTyping_Extensions==4.12.2 ; python_version>'3'\n"
                                 "pkg[extra]==1.0 \\\n    --hash=sha256:x\n--index-url y\n")
        self.assertEqual(pins, {"absl-py": ("absl-py", "2.3.1"),
                                "typing-extensions": ("Typing_Extensions", "4.12.2"),
                                "pkg": ("pkg", "1.0")})
        resolved = {"absl-py": ("absl_py", "2.3.1"), "typing-extensions": ("typing_extensions", "4.13.0"),
                    "peft": ("peft", "0.13.2")}
        self.assertEqual(deps.delta(resolved, pins), [("peft", "0.13.2"), ("typing_extensions", "4.13.0")])

    def test_stub_wheelhouse(self):
        prof = deps.load_profile()
        d = deps.stub_wheelhouse(prof)
        stubs = sorted(p.name for p in d.glob("*.whl"))
        self.assertEqual(len(stubs), len(prof.pins))
        self.assertIn("torch-2.9.0+cu129-py3-none-any.whl", stubs)   # local versions survive
        with zipfile.ZipFile(d / "psutil-5.9.0-py3-none-any.whl") as z:
            self.assertEqual(sorted(z.namelist()), ["psutil-5.9.0.dist-info/METADATA",
                                                    "psutil-5.9.0.dist-info/RECORD",
                                                    "psutil-5.9.0.dist-info/WHEEL"])
        self.assertEqual(deps.stub_wheelhouse(prof), d)                # cached

    def test_profile_and_source(self):
        prof = deps.load_profile()
        self.assertEqual((prof.python_version, prof.uv_platform, prof.abi),
                         ("3.12", "x86_64-manylinux_2_39", "cp312"))
        self.assertEqual(len(prof.pins), 433)
        src = deps.Source(index_url="https://user:tok@mirror.example:8443/simple/?x=1")
        self.assertEqual(src.describe(), "index https://mirror.example:8443/simple/")
        self.assertEqual(deps.Source(find_links=["/w"]).args(), ["--no-index", "--find-links", "/w"])
        with self.assertRaises(deps.DepsError):
            project, _ = pj.init("nosrc", self.notebook_file())
            deps.vendor(project.dir, deps.Source())

    @unittest.skipUnless(shutil.which("uv"), "uv not on PATH")
    def test_vendor_offline_with_uv(self):
        wheels = self.tmp / "wheels"
        wheels.mkdir()
        make_wheel(wheels, "airlabfake", "0.1.0", requires=["absl-py"])
        make_wheel(wheels, "absl-py", "2.3.1")       # pinned in the v5 base: must not be vendored
        project, _ = pj.init("v", self.notebook_file())
        (project.dir / "requirements.txt").write_text("airlabfake\n")
        res = deps.vendor(project.dir, deps.Source(find_links=[str(wheels)]), tool="uv")
        self.assertEqual((res.resolved, res.in_base, res.vendored), (2, 1, [("airlabfake", "0.1.0")]))
        vendor = project.dir / "vendor"
        self.assertTrue((vendor / "airlabfake" / "__init__.py").is_file())
        self.assertFalse((vendor / "absl_py").exists())
        manifest = deps.read_manifest(vendor)
        self.assertEqual(manifest["packages"], ["airlabfake==0.1.0"])
        self.assertEqual(deps.missing_from_vendor(vendor, manifest["packages"]), [])
        self.assertEqual(deps.missing_from_vendor(vendor, ["nope==1"]), ["nope==1"])
        rc, out, _ = self.cli("check", "v")
        self.assertIn("vendor/: 1 package(s) beyond the base env", out)

    @unittest.skipUnless(subprocess.run([sys.executable, "-m", "pip", "--version"],
                                        capture_output=True).returncode == 0, "pip not importable")
    def test_vendor_offline_with_pip(self):
        wheels = self.tmp / "wheels"
        wheels.mkdir()
        make_wheel(wheels, "airlabfake", "0.1.0", requires=["absl-py"])
        make_wheel(wheels, "absl-py", "2.3.1")
        project, _ = pj.init("vp", self.notebook_file())
        (project.dir / "requirements.txt").write_text("airlabfake\n")
        res = deps.vendor(project.dir, deps.Source(find_links=[str(wheels)]), tool="pip")
        self.assertEqual((res.resolved, res.in_base, res.vendored), (2, 1, [("airlabfake", "0.1.0")]))
        self.assertTrue((project.dir / "vendor" / "airlabfake" / "__init__.py").is_file())
        self.assertEqual((project.dir / ".airlab" / "delta.txt").read_text(), "airlabfake==0.1.0\n")


# ── CLI end to end with fake AIR binaries ────────────────────────────────────────────────

FAKE = r'''#!{python}
import json, os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_AIR_LOG"], "a") as f:
    f.write(json.dumps({{"argv": args, "cwd": os.getcwd()}}) + "\n")
words = [a for a in args if not a.startswith("-")]
def out(data):
    text = json.dumps({{"v": 1, "ts": "t", "data": data}}, indent={indent})
    print("[INFO] Using Profile: fake\n" + text if {preamble} else text)
if "run" in words:
    out({{"status": "DRY_RUN_OK", "dry_run": True}} if "--dry-run" in args
        else {{"status": "PENDING", "run_id": "777", "dashboard_url": "https://x/jobs/runs/777"}})
elif "get" in words:
    out({{"run_id": "777", "status": "SUCCESS", "dashboard_url": "https://x/r/777",
          "mlflow_url": "https://x/ml/777"}})
elif "logs" in words:
    print("log line from node 0")
elif "version" in words:
    print("Databricks CLI v1.20.0")
'''


class CliFlowTest(Env):
    def fake(self, name: str, indent, preamble: bool) -> Path:
        d = self.tmp / "fakebin"
        d.mkdir(exist_ok=True)
        p = d / name
        p.write_text(FAKE.format(python=sys.executable, indent=indent, preamble=preamble))
        p.chmod(0o755)
        os.environ["FAKE_AIR_LOG"] = str(self.tmp / "calls.jsonl")
        self.use_air(str(p))
        return p

    def calls(self) -> list[dict]:
        return [json.loads(l) for l in (self.tmp / "calls.jsonl").read_text().splitlines()]

    def init_good(self) -> None:
        nbtext = NOTEBOOK.replace("import fakepkg\n", "").replace(" fake={fakepkg.VALUE}", "")
        (self.tmp / "nb.py").write_text(nbtext)
        rc, out, err = self.cli("init", "ft", "--from", str(self.tmp / "nb.py"))
        self.assertEqual(rc, 0, err)
        self.assertIn("requirements.txt  2 from %pip: peft==0.13.2, trl>=0.11", out)
        # requirements need vendoring before check passes; empty them for the flow test
        (self.tmp / "projects/ft/requirements.txt").write_text("# none\n")

    def test_run_status_logs_with_databricks_flavor(self):
        self.fake("databricks", indent=2, preamble=False)
        self.init_good()
        rc, out, err = self.cli("check", "ft", "-p", "prof")
        self.assertEqual(rc, 0, out + err)
        self.assertIn("remote dry run: DRY_RUN_OK", out)
        self.assertIn("nothing dropped", out)
        rc, out, err = self.cli("run", "ft", "-p", "prof", "--param", "lr=5e-4", "--nodes", "1")
        self.assertEqual(rc, 0, out + err)
        self.assertIn("submitted run 777", out)
        run_call = [c for c in self.calls() if "run" in c["argv"] and "--dry-run" not in c["argv"]][-1]
        self.assertEqual(run_call["argv"][:4], ["air", "run", "--file", "workload.yaml"])
        self.assertIn("parameters.lr=5e-4", run_call["argv"])
        self.assertEqual(run_call["argv"].count("--override"), 2)   # repeated flag form
        self.assertEqual(Path(run_call["cwd"]).resolve(), (self.tmp / "build/ft").resolve())
        self.assertEqual(pj.last_run_id(pj.load("ft")), "777")
        rc, out, err = self.cli("status", "ft", "-p", "prof")
        self.assertEqual(rc, 0, err)
        self.assertIn("run 777 -> SUCCESS", out)
        self.assertIn("mlflow    https://x/ml/777", out)
        rc, out, _ = self.cli("list")
        self.assertIn("last run 777 PENDING", out)

    def test_standalone_flavor_and_spend_gate(self):
        self.fake("air", indent="None", preamble=True)
        self.init_good()
        rc, _out, err = self.cli("run", "ft", "--hw", "GPU_8xH100", "--nodes", "2")
        self.assertEqual(rc, 2)
        self.assertIn("--confirm-spend", err)
        rc, out, err = self.cli("run", "ft", "--hw", "GPU_8xH100", "--nodes", "2", "--confirm-spend")
        self.assertEqual(rc, 0, out + err)
        argv = self.calls()[-1]["argv"]
        self.assertEqual(argv[:2], ["--json", "run"])
        i = argv.index("--override")
        self.assertEqual(argv[i:i + 3], ["--override", "compute.accelerator_type=GPU_8xH100",
                                         "compute.num_accelerators=16"])
        rc, out, _ = self.cli("run", "ft", "--print-only", "--hw", "GPU_1xH100")
        self.assertIn("compute.accelerator_type=GPU_1xH100", out)

    def test_missing_credentials_point_at_the_profile_flag(self):
        exe = self.fake("databricks", indent=2, preamble=False)
        exe.write_text(exe.read_text().replace(
            'if "run" in words:',
            'if "run" in words and "-p" not in args:\n'
            '    print("Error: default auth: cannot configure default credentials", file=sys.stderr)\n'
            '    sys.exit(1)\nelif "run" in words:'))
        self.init_good()
        rc, _out, err = self.cli("run", "ft", "--dry-run")
        self.assertEqual(rc, 2)
        self.assertIn("cannot configure default credentials", err)
        self.assertIn("pass -p <profile>", err)
        rc, out, err = self.cli("run", "ft", "--dry-run", "-p", "prof")
        self.assertEqual(rc, 0, out + err)

    def test_check_blocks_errors(self):
        self.fake("databricks", indent=2, preamble=False)
        (self.tmp / "bad.py").write_text(BAD_CELLS)
        rc, out, _ = self.cli("init", "bad", "--from", str(self.tmp / "bad.py"))
        self.assertEqual(rc, 0)
        self.assertIn("fix the", out)
        rc, out, _ = self.cli("run", "bad", "-p", "prof")
        self.assertEqual(rc, 1)
        self.assertIn("%run isn't supported", out)
        self.assertFalse((self.tmp / "calls.jsonl").exists() and
                         any("run" in c["argv"] for c in self.calls()))

    def test_check_flags_unvendored_requirements(self):
        self.fake("databricks", indent=2, preamble=False)
        rc, _, _ = self.cli("init", "ft", "--from", str(self.notebook_file()))
        rc, out, _ = self.cli("check", "ft")
        self.assertEqual(rc, 1)
        self.assertIn("vendor/ isn't built", out)




# ── Windows: files for Linux stay UTF-8/LF, printed commands suit cmd.exe ────────────────

class WindowsTest(Env):
    def test_staged_files_are_utf8_lf(self):
        # A notebook saved with CRLF and non-ASCII characters, as a Windows editor leaves it, read
        # by a Python whose default text encoding is not UTF-8 (ASCII here, an ANSI page on Windows).
        text = NOTEBOOK.replace("Trains a small model.", "Trains a small model \u2014 caf\u00e9.")
        path = self.tmp / "nb.py"
        path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
        env = {**os.environ, "LC_ALL": "C", "LANG": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0",
               "PYTHONPATH": str(pj.REPO), "AIRLAB_AIR": str(self.tmp / "no-such-cli")}
        probe = subprocess.run([sys.executable, "-c", "import locale; print(locale.getpreferredencoding(False))"],
                               capture_output=True, text=True, env=env)
        if "utf" in probe.stdout.lower():
            self.skipTest("can't get a non-UTF-8 default encoding on this platform")

        def airlab(*args):
            return subprocess.run([sys.executable, "-m", "utils.airlab", *args],
                                  capture_output=True, env=env)

        r = airlab("init", "win", "--from", str(path))
        self.assertEqual(r.returncode, 0, r.stderr)
        r = airlab("check", "win")          # stages; fails only on the missing AIR CLI
        self.assertNotIn(b"Traceback", r.stderr, r.stderr)
        staged = self.tmp / "build" / "win"
        for name in ("main.py", pj.ENTRY, "workload.yaml"):
            self.assertNotIn(b"\r", (staged / name).read_bytes(), name)
        self.assertIn("caf\u00e9".encode("utf-8"), (staged / "main.py").read_bytes())
        self.assertEqual(airlab("--help").returncode, 0)   # the help text has non-ASCII characters

    def test_write_never_emits_crlf(self):
        with mock.patch("os.linesep", "\r\n"):
            textio.write(self.tmp / "f.sh", "a\nb\n")
            textio.append(self.tmp / "f.sh", "c\n")
        self.assertEqual((self.tmp / "f.sh").read_bytes(), b"a\nb\nc\n")

    def test_printed_commands_use_cmd_quoting_on_windows(self):
        argv = ["databricks", "jobs", "run-now", "--json", '{"job_id": 7, "job_parameters": {"lr": "1e-4"}}']
        self.assertIn("'{", textio.cmdline(argv))
        with mock.patch("os.name", "nt"):
            line = textio.cmdline(argv)
            self.assertNotIn("'", line)
            self.assertIn('"{\\"job_id\\": 7', line)
            self.assertTrue(textio.cd_and(Path("C:/b/ft"), ["databricks", "air"]).startswith("cd /d "))

    def test_cmd_launcher_is_crlf_and_matches_bash_launcher(self):
        raw = (pj.REPO / "airlab.cmd").read_bytes()
        self.assertEqual(raw.count(b"\n"), raw.count(b"\r\n"))
        self.assertIn(b"-m utils.airlab %*", raw)
        self.assertIn(b"-m utils.airlab", (pj.REPO / "airlab").read_bytes())


# ── airlab job: widgets as Jobs parameters ───────────────────────────────────────────────

FAKE_DBX = r'''#!{python}
import json, os, sys, tarfile
args = sys.argv[1:]
entry = {{"argv": args}}
if args[:2] == ["fs", "cp"] and args[2].endswith(".tar.gz"):
    with tarfile.open(args[2]) as tar:
        entry["members"] = sorted(tar.getnames())
if args[:2] == ["fs", "cp"] and args[2].endswith(".json"):
    entry["json"] = json.load(open(args[2]))
if args[:2] == ["workspace", "import-dir"]:
    entry["files"] = sorted(os.listdir(args[2]))
if args[:2] == ["api", "post"]:
    entry["body"] = json.load(open(args[args.index("--json") + 1][1:]))
with open(os.environ["FAKE_AIR_LOG"], "a") as f:
    f.write(json.dumps(entry) + "\n")
if args[:1] == ["version"]:
    print("Databricks CLI v1.20.0")
elif args[:2] == ["current-user", "me"]:
    print(json.dumps({{"userName": "dev@example.com"}}))
elif args[:3] == ["api", "post", "/api/2.2/jobs/create"]:
    print(json.dumps({{"job_id": 4242}}))
elif args[:2] == ["api", "post"]:
    print("{{}}")
'''

JOB_NOTEBOOK = textwrap.dedent('''\
    # Databricks notebook source
    dbutils.widgets.text("lr", "2e-4")
    dbutils.widgets.dropdown("mode", "fast", ["fast", "slow"])
    dbutils.widgets.text("experiment", "baseline")
    print(dbutils.widgets.get("lr"), dbutils.widgets.get("mode"), dbutils.widgets.get("experiment"))
    ''')


class JobTest(Env):
    def setUp(self) -> None:
        super().setUp()
        d = self.tmp / "fakebin"
        d.mkdir()
        exe = d / "databricks"
        exe.write_text(FAKE_DBX.format(python=sys.executable))
        exe.chmod(0o755)
        os.environ["FAKE_AIR_LOG"] = str(self.tmp / "calls.jsonl")
        self.use_air(str(exe))
        (self.tmp / "nb.py").write_text(JOB_NOTEBOOK)
        rc, _out, err = self.cli("init", "ft", "--from", str(self.tmp / "nb.py"))
        self.assertEqual(rc, 0, err)
        self.workload = self.tmp / "projects/ft/workload.yaml"
        self.workload.write_text(self.workload.read_text().replace(
            "# usage_policy_name: <your team's usage policy>", "usage_policy_name: team-policy"))

    def calls(self) -> list[dict]:
        log = self.tmp / "calls.jsonl"
        return [json.loads(l) for l in log.read_text().splitlines()] if log.is_file() else []

    def job(self, *extra: str) -> tuple[int, str, str]:
        return self.cli("job", "ft", "-p", "prof", "--volume", "/Volumes/c/s/v/jobs", *extra)

    def test_block_items(self):
        text = 'parameters:   # widgets\n  lr: "2e-4"   # quoted\n  epochs: 3  # plain\n  q: \'a b\'\nnext: 1\n'
        self.assertEqual(pj.yaml_block_items(text, "parameters"), {"lr": "2e-4", "epochs": "3", "q": "a b"})
        self.assertEqual(pj.yaml_block_items(text, "secrets"), {})

    def test_widgets_become_job_parameters(self):
        # workload.yaml wins over the notebook default; a per-project edit must reach the job.
        self.workload.write_text(self.workload.read_text().replace('lr: "2e-4"', 'lr: "1e-3"'))
        rc, out, err = self.job("--cluster-id", "0101-abc")
        self.assertEqual(rc, 0, out + err)
        self.assertIn("created job 4242 (airlab-ft)", out)
        self.assertIn("widgets as job parameters: lr, mode", out)
        self.assertIn("experiment", out.split("WARN", 1)[1].splitlines()[0])   # reserved launcher name
        calls = self.calls()
        body = next(c["body"] for c in calls if c["argv"][:2] == ["api", "post"])
        params = {p["name"]: p["default"] for p in body["parameters"]}
        self.assertEqual((params["lr"], params["mode"]), ("1e-3", "fast"))
        self.assertEqual(params["workload_parameter_names"], "lr,mode")
        self.assertEqual(json.loads(params["workload_parameters"]), {"experiment": "baseline"})
        self.assertEqual(params["experiment"], "ft")                 # the launcher's own widget
        ws = "/Workspace/Users/dev@example.com/.airlab/jobs/ft"
        self.assertEqual(params["code_source_path"], "/Volumes/c/s/v/jobs/ft/ft.tar.gz")
        self.assertEqual(params["jobs_environment_file"], "/Volumes/c/s/v/jobs/ft/jobs-environment.json")
        self.assertEqual(params["command_path"], f"{ws}/airlab_entry.sh")
        self.assertEqual(params["mlflow_experiment_directory"], f"{ws}/experiments")
        self.assertIn(["workspace", "mkdirs", f"{ws}/experiments", "-p", "prof"], [c["argv"] for c in calls])
        self.assertEqual((params["usage_policy_name"], params["usage_policy_id"]), ("team-policy", ""))
        self.assertEqual((params["accelerator_type"], params["accelerator_count"]), ("GPU_1xA10", "1"))
        self.assertEqual(params["timeout_seconds"], "3600")
        (task,) = body["tasks"]
        self.assertEqual(task["notebook_task"]["notebook_path"], f"{ws}/tool/run_ai_runtime_job")
        self.assertEqual((task["existing_cluster_id"], task["max_retries"]), ("0101-abc", 0))
        # What was uploaded: one enclosing directory in the archive, the base env, the launcher.
        archive = next(c for c in calls if "members" in c)
        self.assertEqual(archive["argv"][3], "dbfs:/Volumes/c/s/v/jobs/ft/ft.tar.gz")
        self.assertIn("ft/main.py", archive["members"])
        self.assertIn("ft/airlab_runtime.py", archive["members"])
        self.assertTrue(all(m == "ft" or m.startswith("ft/") for m in archive["members"]))
        spec = next(c["json"] for c in calls if "json" in c)
        self.assertEqual(spec, {"base_environment": "workspace-base-environments/databricks_ai_v5",
                                "dependencies": []})
        tool = next(c for c in calls if "files" in c)
        self.assertEqual(tool["files"], ["run_ai_runtime_job.py", "submit_ai_runtime_job.py"])
        self.assertEqual(tool["argv"][3], f"{ws}/tool")
        self.assertTrue(all(c["argv"][-2:] == ["-p", "prof"] for c in calls if c["argv"] != ["version"]))
        self.assertIn('"job_id": 4242', out.split("next:", 1)[1])

    def test_second_deploy_resets_the_same_job(self):
        self.assertEqual(self.job("--cluster-id", "0101-abc")[0], 0)
        rc, out, err = self.job("--cluster-id", "0101-abc")
        self.assertEqual(rc, 0, out + err)
        self.assertIn("reset job 4242", out)
        resets = [c["body"] for c in self.calls() if c["argv"][:3] == ["api", "post", "/api/2.2/jobs/reset"]]
        self.assertEqual([r["job_id"] for r in resets], [4242])
        self.assertEqual(resets[0]["new_settings"]["name"], "airlab-ft")
        # The remembered workspace dir is reused, so the user is not looked up again.
        self.assertEqual(sum(c["argv"][:2] == ["current-user", "me"] for c in self.calls()), 1)

    def test_dry_run_changes_nothing(self):
        rc, out, err = self.job("--serverless", "--usage-policy-id", "pol-1", "--nodes", "2",
                                "--hw", "GPU_8xH100", "--dry-run")
        self.assertEqual(rc, 0, out + err)
        settings = json.loads(out[out.index("{"):out.rindex("}") + 1])
        params = {p["name"]: p["default"] for p in settings["parameters"]}
        self.assertEqual(settings["usage_policy_id"], "pol-1")
        self.assertEqual((params["usage_policy_id"], params["usage_policy_name"]), ("pol-1", ""))
        self.assertEqual((params["accelerator_type"], params["accelerator_count"]), ("GPU_8xH100", "16"))
        self.assertNotIn("existing_cluster_id", settings["tasks"][0])
        self.assertEqual([c["argv"] for c in self.calls() if c["argv"] != ["version"]], [])
        self.assertFalse((self.tmp / "projects/ft/.airlab/job.json").exists())

    def test_rejections(self):
        rc, _out, err = self.job("--serverless")
        self.assertEqual(rc, 2)
        self.assertIn("--serverless needs --usage-policy-id", err)
        rc, _out, err = self.cli("job", "ft", "--volume", "/tmp/x", "--cluster-id", "c", "--dry-run")
        self.assertEqual(rc, 2)
        self.assertIn("/Volumes/", err)
        self.workload.write_text(self.workload.read_text().replace("usage_policy_name: team-policy", ""))
        rc, _out, err = self.job("--cluster-id", "c", "--dry-run")
        self.assertEqual(rc, 2)
        self.assertIn("usage_policy_name", err)
        self.workload.write_text(self.workload.read_text() + "secrets:\n  AIRLAB_SECRET__ML__HF_TOKEN: ml/hf-token\n")
        rc, _out, err = self.job("--cluster-id", "c", "--usage-policy-name", "p", "--dry-run")
        self.assertEqual(rc, 2)
        self.assertIn("no secrets channel", err)
        self.assertEqual([c["argv"] for c in self.calls() if c["argv"] != ["version"]], [])

    def test_failed_upload_stops_before_job_create(self):
        exe = Path(aircli.flavor()[1])
        exe.write_text(exe.read_text() + 'if args[:2] == ["fs", "cp"]:\n    sys.exit("PERMISSION_DENIED: no write on volume")\n')
        rc, _out, err = self.job("--cluster-id", "0101-abc")
        self.assertEqual(rc, 2)
        self.assertIn("uploading the code archive failed: PERMISSION_DENIED", err)
        self.assertFalse(any(c["argv"][:2] == ["api", "post"] for c in self.calls()))


if __name__ == "__main__":
    unittest.main()
