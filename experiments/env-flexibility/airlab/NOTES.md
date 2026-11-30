# airlab: existing notebook → AIR workload with vendored deps

Tooling: `./airlab` (utils/airlab/, guide: docs/cookbook/submit-a-notebook-with-airlab.md).
Question: does a Databricks source-format notebook, converted by airlab and staged with an unpacked
`vendor/`, run correctly as an AIR CLI workload, submitted with the Databricks CLI's built-in
`databricks air`?

## Status: not run on a workspace (2026-11-10)

No live receipt yet. Everything below "Verified locally" was checked on a laptop only.

## Verified locally (2026-11-10)

- Unit and flow tests: 24 pass on Python 3.8 and 3.12 (`python3 -m unittest discover -s utils/airlab/tests -t .`),
  including offline vendoring through both uv and pip, and submit → status against fake `air` /
  `databricks` binaries in both spellings.
- The example notebook (utils/airlab/examples/gpu_smoke_notebook.py) converted, staged and run from its
  staged directory with `CODE_SOURCE_PATH` / `HYPERPARAMETERS_PATH` set by hand. It printed `AIRLAB_SMOKE_OK`
  with `emoji` imported from `vendor/` (a real wheel from the index), and `AIRLAB_NOTEBOOK_EXIT ok`.
- `airlab deps` against public PyPI for `emoji==2.15.0, peft, trl, lightning`: 13 resolved, 11 already
  in the env v5 base, 2 vendored (7.2 MB). Without stub wheels for the base pins, resolution failed:
  `psutil==5.9.0` (a base pin) has no compatible wheel, and `torch==2.9.0+cu129` isn't on public indexes.
- Generated workload.yaml: Databricks CLI **1.20.0** release binary parsed it strictly and applied repeated
  `--override` flags, stopping only at auth (bogus host). A deliberately misspelled field was rejected
  locally, so parsing is strict.
- Snapshot rule (read from databricks/cli v1.20.0 source, cmd/air/snapshot_package.go):
  `git ls-files --cached --others --exclude-standard`, so gitignored paths are dropped. airlab stages
  outside the repo and `check` reruns that listing.

## Pre-registered first run (do this first on any new workspace)

```bash
./airlab init gpu-smoke --from utils/airlab/examples/gpu_smoke_notebook.py
./airlab deps gpu-smoke --index-url <mirror>        # or --from-volume / --find-links
./airlab check gpu-smoke -p <profile>               # must end with DRY_RUN_OK
./airlab run gpu-smoke -p <profile> --watch         # GPU_1xA10, timeout 60
```

Pass, all from the run's logs: `AIRLAB_START ... python=/opt/databricks-environments/databricks-ai/bin/python`,
`vendored emoji 2.15.0 from <CODE_SOURCE_PATH>/vendor/emoji/__init__.py`, `AIRLAB_SMOKE_OK`, and
`AIRLAB_NOTEBOOK_EXIT ok`, plus run state SUCCESS. Also record whether `torch` was importable and
`cuda` true (settles the env v5 torch question in the vendoring survey) and the matmul TFLOPS.

Open questions this run answers:

1. Is `HYPERPARAMETERS_PATH` set for a CLI-submitted run, and does it hold the `parameters` block?
   (The shim falls back to widget defaults if not, so check the printed `size`.)
2. Does `/opt/databricks-environments/databricks-ai/bin/python` exist on env v5 (the entrypoint falls
   back to `python3`)?
3. Do `%sh` commands (`nvidia-smi`) exist in the container?

## Receipts

| Date | Workspace | Run | Result |
|---|---|---|---|
| — | — | — | not run yet |
