# Submit an existing notebook with airlab

You have a notebook that trains something, and you want it to run as an AI Runtime (AIR) workload:
on a chosen GPU shape, possibly several nodes, with packages that can't come from PyPI at run time.
`./airlab` walks you through that from a clone of this repo:

```bash
./airlab init train --from my_notebook.py           # 1. scaffold projects/train/
./airlab deps train --index-url <your mirror>       # 2. vendor what the base env lacks
./airlab check train -p <profile>                   # 3. preflight + remote dry run
./airlab run train -p <profile> --watch             # 4. submit, follow logs, print a receipt
```

What you need: `python3` (3.8 or newer), `git`, and the Databricks CLI 1.18 or newer, which includes
`databricks air`. Nothing to `pip install`: airlab uses the standard library only.

**On Windows** (cmd.exe, ConEmu, PowerShell) use `airlab.cmd` in the repo root instead of
`./airlab`; the commands and options are the same. Call it by its full path, for example
`C:\src\databricks-air-lab\airlab.cmd init train --from my_notebook.py`. It needs Python from
the `py` launcher or `python` on PATH. To keep projects outside the clone, set
`AIRLAB_PROJECTS` to a folder of your own first (`set AIRLAB_PROJECTS=%USERPROFILE%\airlab-work\projects`).
airlab writes the files that go to the container as UTF-8 with LF line endings whatever the
console code page is. The Windows launcher has not been run on a Windows machine yet.

!!! warning "Not yet run on a workspace"
    Every step is tested locally, including running a converted notebook from its staged directory
    and validating the generated YAML with Databricks CLI 1.20.0. No converted notebook has a live
    AIR receipt yet. Until one is recorded, treat a first run as a trial: start on `GPU_1xA10` with
    the example below.

## 1. Start from your notebook

Export it as a **Source file** (Workspace: ⋮ > Export > Source file). You get a `.py` with
`# COMMAND ----------` between cells. `.ipynb` exports aren't supported. airlab can also export it
for you:

```bash
./airlab init train --from-workspace /Users/you@example.com/train -p <profile>
./airlab init train --from my_notebook.py --hw GPU_8xH100 --nodes 2 --launcher torchrun
```

`init` creates `projects/train/`:

| File | What it is | Yours to edit? |
|---|---|---|
| `src/my_notebook.py` | a copy of your notebook; helper modules can sit next to it | yes; re-import with `init --force` |
| `workload.yaml` | the AIR workload: compute, environment v5, parameters, secrets | yes (`databricks air run -h config`) |
| `requirements.txt` | packages beyond the base environment, seeded from `%pip` cells | yes |
| `vendor/` | vendored packages, built by `airlab deps` (gitignored) | no |

It also prints findings, the parts of the notebook that won't behave the same under AIR.
**Errors block submission**:

| In the notebook | Under AIR |
|---|---|
| Python cells | run in order, as one script (`main.py`) |
| `%pip install ...` | moved to `requirements.txt`, vendored, never installed at run time |
| `dbutils.widgets.*` | values from the workload's `parameters`; `--param name=value` per run; job parameters with `airlab job` |
| `dbutils.secrets.get("scope", "key")` | added to the workload's `secrets` block, read from an env var |
| `dbutils.notebook.exit(v)` | prints `AIRLAB_NOTEBOOK_EXIT v` and ends the script |
| `display()` | prints |
| `%restart_python`, `dbutils.library.restartPython()` | skipped: packages come from `vendor/`, so there is nothing to restart for |
| `dbutils.notebook.entry_point...getContext().notebookPath().get()` | returns where the notebook sits in the run's code, `<code>/src/<name>`; its directory holds the files you put in `src/`. `"/Workspace" + path` gives the same path. Other context calls raise |
| `%sh` | runs with bash (warning: check the commands exist in the container) |
| `%md`, `DBTITLE` | kept as comments |
| `%run`, `%sql` / `%scala` / `%r`, `dbutils.fs`, `dbutils.notebook.run` | **error**: import shared code as a module from `src/`; use ordinary file I/O on `/Workspace` or `/Volumes` paths |
| `spark` | warning: whether a Spark session exists in an AIR container is unverified |

A widget read with no literal default and a non-literal secret lookup are warnings. Add those to
`workload.yaml` by hand.

## 2. Vendor dependencies

PyPI is assumed unreachable from the workload, so every package beyond the base environment is
unpacked into `vendor/` and rides along in the code snapshot. That is the one vendoring method with
a receipt in this lab (vendored-wheels variant A). `airlab deps` resolves your requirements for the
AIR container (linux x86_64, CPython 3.12) against the captured environment v5 pins (433 packages),
and vendors only the difference:

```text
$ ./airlab deps train --index-url https://<mirror>/simple
resolved 13 package(s): 11 already in the base env, 2 vendored (7.2 MB)
  + emoji==2.15.0
  + lightning==2.6.6
```

Pick the package source you have:

- **A mirror the laptop can reach**: `--index-url <url>` (or `$AIRLAB_INDEX_URL`; `--save` stores it
  in the project).
- **A classic cluster that can reach the mirror**: build the wheelhouse there with
  `experiments/env-flexibility/vendored-wheels/orchestrated/build_wheelhouse`, write it to a volume,
  then `./airlab deps train --from-volume /Volumes/<catalog>/<schema>/<vol>/wheelhouse -p <profile>`.
- **Wheels carried in**: `--find-links <dir>`.

airlab never falls back to public PyPI. It uses `uv` if it's on PATH, else `python3 -m pip`
(pip 22.2 or newer).

If a requirement conflicts with the base environment, `deps` fails on your laptop, not at run time,
and names the base's version:

```text
hint: the databricks_ai_v5 base already ships peft==0.17.1; requirements.txt asks for `peft==0.13.2`.
```

Use the base's version. Vendoring a different one would shadow the base's copy, and with compiled
packages that tends to break in ways that are hard to debug.

## 3. Check

```bash
./airlab check train              # local: conversion, workload.yaml, vendor/, snapshot contents
./airlab check train -p <profile> # + `databricks air run --dry-run` against the workspace
```

The AIR CLI's snapshot leaves out anything gitignored, which would silently drop `vendor/`. airlab
therefore stages each run in `~/.air-lab/build/<project>/`, outside the repo, and `check` reruns
the CLI's own file listing there to show that nothing is dropped.

## 4. Run and follow

```bash
./airlab run train -p <profile> --dry-run                    # the workspace validates; nothing runs
./airlab run train -p <profile> --param lr=1e-4 --watch      # submit, stream logs, receipt
./airlab run train -p <profile> --hw GPU_8xH100 --nodes 2 --confirm-spend
./airlab status train -p <profile>                           # last run's state + run/MLflow links
./airlab logs train -p <profile> --node 1
./airlab list                                                # projects and their last run
```

Anything other than `GPU_1xA10` needs `--confirm-spend`. `-o KEY=VALUE` passes any workload field
through, for example `-o usage_policy_name="<your team's policy>"`. `--print-only` shows the exact
`databricks air run` command without running it.

Uploads and the MLflow experiment go under your own `/Workspace/Users/<you>/` folder; nothing needs
`/Workspace/Shared`. The workload pins environment version 5. The CLI defaults to 6 when it's unset,
and `vendor/` is resolved against v5.

## 5. Make it a job with widget parameters

`airlab run` submits one run, and widgets travel as the workload's `parameters`. To schedule the
notebook, or trigger it with run-now and different widget values, create a Jobs job:

```bash
./airlab job train -p <profile> --volume /Volumes/<catalog>/<schema>/<volume>/airlab \
  --cluster-id <classic-cluster-id> --dry-run       # print the job settings; change nothing
./airlab job train -p <profile> --volume /Volumes/<catalog>/<schema>/<volume>/airlab \
  --cluster-id <classic-cluster-id>                 # upload and create the job
databricks jobs run-now --json '{"job_id": <id>, "job_parameters": {"lr": "1e-4"}}' -p <profile>
```

Every widget becomes a job parameter of the same name. Its default is the value in `workload.yaml`
`parameters`, or the notebook's own default when the widget isn't listed there. Run `airlab job`
again after changing the notebook or `vendor/`: it uploads again and resets the same job.

An AI Runtime task can't read Jobs parameters itself. The job therefore has one task, a small
launcher notebook, which Jobs hands the parameters to. The launcher writes them to a
`hyperparameters.yaml` and submits the AIR run, where `dbutils.widgets.get` reads that file as it
does under `airlab run`. That launcher is the one in
`experiments/env-flexibility/vendored-wheels/orchestrated/`; its README has the details.

| Needs | Why |
|---|---|
| `--volume` | the code archive and the environment spec are uploaded there |
| `--cluster-id` or `--serverless` | compute for the launcher notebook, not for training; `--serverless` also needs `--usage-policy-id` |
| a usage policy | `usage_policy_name` in `workload.yaml`, or `--usage-policy-name` / `--usage-policy-id` |
| the Databricks CLI | the standalone `air` can't upload files or create jobs |

Limits:

- A project with `secrets` in `workload.yaml` is refused: the launcher has no secrets channel yet.
- A widget named like one of the launcher's own parameters (`experiment`, `timeout_seconds`,
  `wait`, ...) is not an individual job parameter. `airlab job` says so, and sends it with its
  default.
- Job parameters are strings, as widget values are.
- The launcher task waits for the AIR run, so its compute stays up for the whole run.
- `airlab job` has not run on a workspace yet. Check the settings with `--dry-run` first.

## Try it with the example

`utils/airlab/examples/gpu_smoke_notebook.py` is a small notebook with widgets, a `%pip` package,
`%sh` and a GPU matmul. Use it for the first run on a new workspace:

```bash
./airlab init gpu-smoke --from utils/airlab/examples/gpu_smoke_notebook.py
./airlab deps gpu-smoke --index-url <mirror>
./airlab run gpu-smoke -p <profile> --watch
```

Pass: the log shows `AIRLAB_SMOKE_OK`, `vendored emoji ... from .../vendor/emoji/...`, and
`AIRLAB_NOTEBOOK_EXIT ok`. Record the run ID, workspace and date in
`experiments/env-flexibility/airlab/NOTES.md`, which pre-registers this run and the questions it
answers. That run is the receipt this page is waiting for.

## How it works

- `utils/airlab/notebook.py` converts the notebook. `utils/airlab/runtime/airlab_runtime.py` is
  the `dbutils` / `display` shim imported at the top of the converted script.
- `utils/airlab/deps.py` resolves against the base pins, using metadata-only stub wheels for base
  packages (whose exact builds, like `torch==2.9.0+cu129`, aren't on public indexes), and installs
  the delta with `--target --no-deps`.
- `utils/airlab/project.py` stages the snapshot directory. Its entrypoint puts `vendor/` first on
  `PYTHONPATH` and runs `main.py` with the AI environment's Python, or with `torchrun` using
  the multi-node variables AIR injects.
- `utils/airlab/aircli.py` picks `databricks air` (CLI ≥ 1.18) or the standalone `air`. The `uat`
  CLI uses it too.

Tests: `python3 -m unittest discover -s utils/airlab/tests -t .`
