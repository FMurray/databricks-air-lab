# Workspace notebooks, AIR GPU usage dashboard, and Genie Agent

One bundle, one command. It copies the repo's workspace-side notebooks (`utils/billing/`, including the reserved GPU
attribution notebook, the Genie serving-layer notebook, and the AIR sessions probe) into your workspace folder. It
also creates and publishes the **AIR GPU usage** dashboard ([DASHBOARD.md](DASHBOARD.md)) and provisions the
**AIR GPU capacity and usage** Genie Agent:

```bash
uv run bundles/workspace-notebooks/deploy.py deploy -p <profile> --var warehouse_id=<sql-warehouse-id> \
    --var catalog=<catalog> --var schema=<schema>
```

`catalog` and `schema` are the scratch schema of the notebook `reserved_gpu_attribution` (`A0 · scratch schema`).
The dashboard reads the `v_*` tables that `reserved_gpu_attribution` writes there. The Genie Agent reads the four
serving views (`mv_gpu_workloads`, `mv_pool_capacity_hourly`, `mv_gpu_usage_hourly`, `g_daily_peaks`) that
`reserved_gpu_genie_layer` builds on top of those tables.

First-time Genie setup takes two deploys:
1. Run `deploy.py deploy` to upload the notebooks and publish the dashboard. If the serving views do not exist yet in
   `<catalog>.<schema>`, `deploy.py` skips the Genie Agent and prints a reminder.
2. Run `reserved_gpu_attribution` (if not already run). Then open `reserved_gpu_genie_layer` on a Pro or Serverless
   SQL warehouse, set `G0` to `<catalog>.<schema>`, and run all cells.
3. Run the same `deploy.py deploy` command again to create or update the Genie Agent.

`deploy.py` uses the Databricks SDK, so no Databricks CLI is needed. `uv run` installs its two dependencies
(`databricks-sdk`, `pyyaml`, declared in the script) on first use, from any directory. Inside the repo's environment
(`uv sync`), `python bundles/workspace-notebooks/deploy.py ...` works too.

Notebooks land in `/Workspace/Users/<you>/databricks-air-lab/`, under the same paths as in the repo. The dashboard
lands at `/Workspace/Users/<you>/AIR GPU usage.lvdash.json`, and the Genie Agent lands in `/Workspace/Users/<you>/`:

```text
/Workspace/Users/<you>/
  AIR GPU usage.lvdash.json          dashboard (published)
  AIR GPU capacity and usage         Genie Agent (created by deploy.py)
  databricks-air-lab/utils/billing/
    reserved_gpu_attribution         SQL notebook
    figures/                         example figures that the notebook shows
    reserved_gpu_genie_layer         SQL notebook (serving tables + UC Metric Views)
    reserved_gpu_attribution_pyspark Python notebook
    air_sessions_probe               Python notebook
    queries.py, reserved_gpu_dashboard.sql, ...  workspace files
```

Find a warehouse ID with `databricks warehouses list -p <profile>` (or SQL Warehouses > the warehouse > its URL).
Genie requires a **Pro** or **Serverless** SQL warehouse. Without `warehouse_id`, deploy copies the notebooks and
skips the dashboard and Genie Agent.

| Command | Does |
|---|---|
| `deploy.py deploy -p <profile> --var warehouse_id=<id> --var catalog=<catalog> --var schema=<schema>` | copies or updates the notebooks; creates or updates and publishes the dashboard; creates or updates the Genie Agent |
| `deploy.py validate -p <profile> --var warehouse_id=<id> --var catalog=<catalog> --var schema=<schema>` | shows what deploy would do (reads the workspace, writes nothing) |
| `deploy.py remove -p <profile>` | deletes the notebooks folder, trashes the dashboard and Genie Agent, and clears old `databricks bundle` deploy state (asks first; `--yes` skips the prompt) |

`BUNDLE_VAR_warehouse_id=<id>` in the environment works instead of `--var`; `destroy` is the same as `remove`.
Without `catalog` and `schema`, the dashboard keeps placeholder names: type the two names in the Catalog and Schema
boxes on the dashboard.

Open a notebook, attach a SQL warehouse or serverless compute, and Run all. The chart cells of
`reserved_gpu_attribution` are SQL, so they run on a SQL warehouse too. Four of its description cells show an example
figure from `figures/`. The attribution notebooks need SELECT on `system.access.audit`, `system.billing.usage` and
`system.lakeflow.*`. Part C of `reserved_gpu_attribution` also reads `system.mlflow.*`. It is the last part, and the
other parts do not need it. The dashboard needs SELECT on the notebook's scratch schema.

## Same config as `databricks bundle`

`deploy.py` reads `databricks.yml` in this folder (the notebooks folder, `sync.paths`, and the dashboard resource) and
`genie.yml` (the Genie Agent definition). Keeping `genie.yml` outside `databricks.yml` preserves compatibility with
Databricks CLI 1.20 (`databricks bundle deploy -p <profile> --var warehouse_id=<id>` still deploys the notebooks and
dashboard). Use `deploy.py` when you also want the Genie Agent and automatic `catalog`/`schema` substitution.

## Changing the Genie Agent

Edit `utils/billing/reserved_gpu_genie_layer.sql` (serving tables and UC Metric Views) or `build_genie_space.py`
(column configs, SQL snippets, example SQL, and instructions), then rebuild and deploy:

```bash
python3 bundles/workspace-notebooks/build_genie_space.py          # rewrites src/air_gpu_capacity.geniespace.json
uv run bundles/workspace-notebooks/deploy.py deploy -p <profile> --var warehouse_id=<id> --var catalog=<catalog> --var schema=<schema>
```

Commit the SQL, the builder script, and the JSON together. The offline test fails if the JSON is out of date.

## Things to know

- **Pass `-p`.** Without it the SDK uses `DATABRICKS_*` environment variables, then `[DEFAULT]` in
  `~/.databrickscfg`, which may not be the workspace you mean.
- **Deploys overwrite.** Sync is one way, from your checkout to the workspace. Edits you make to the deployed copies
  (such as filling in `v_params`) are replaced on the next deploy, and files you delete from `utils/billing/` are
  deleted remotely. The same goes for the dashboard. Clone a notebook or the dashboard in the workspace (⋮ > Clone)
  before customising it.
- **Private files stay private.** Only files git tracks, or would track (`.gitignore` applies), are copied, so
  `docs/private/` (including the pre-filled attribution notebook) is never uploaded. Import that one by hand if you
  need it: `databricks workspace import /Workspace/Users/<you>/reserved_gpu_attribution_filled --file
  docs/private/reserved_gpu_attribution_filled.sql --format SOURCE --language SQL -p <profile>`.
- **Viewers of the dashboard need SELECT on the notebook's scratch schema**: it's published without embedded
  credentials (see [DASHBOARD.md](DASHBOARD.md)).
- **`bundle destroy` alone leaves the notebooks.** It deletes only the CLI's deploy state under
  `~/.bundle/air-lab-notebooks/`, because the notebooks live outside it. `deploy.py remove` deletes all of it.

## Adding notebooks

Add a folder to `sync.paths` in `databricks.yml` (paths are relative to this directory, for example
`../../experiments/classic-ml`). Source-format notebooks (first line `# Databricks notebook source` or
`-- Databricks notebook source`) become notebooks, and everything else becomes a workspace file.

`utils/verification/uat-notebooks/` isn't included yet: several of those notebooks hard-code
`/Workspace/Shared/databricks-air-lab`, which doesn't exist in every workspace.

## Changing the dashboard

Edit `utils/billing/reserved_gpu_dashboard.sql` (the datasets) or the layout in `build_dashboard.py`, then rebuild
and deploy:

```bash
python3 bundles/workspace-notebooks/build_dashboard.py          # rewrites src/air_gpu_usage.lvdash.json
uv run bundles/workspace-notebooks/deploy.py deploy -p <profile> --var warehouse_id=<id> --var catalog=<catalog> --var schema=<schema>
```

Commit the SQL, the script and the JSON together; the offline test fails if the JSON is stale.

## Tested offline

`tests/test_deploy_offline.py` runs `deploy.py` (validate, deploy twice, remove) and, if a CLI is available, a real
`databricks bundle deploy`, against an in-memory fake of the workspace and Lakeview APIs, then checks what landed
where. It also checks the dashboard JSON is fresh, the parameters of each dataset match its SQL, and every widget
field is a column of its dataset. It never reads your `~/.databrickscfg`.

```bash
uv run --with databricks-sdk --with pyyaml python bundles/workspace-notebooks/tests/test_deploy_offline.py
DATABRICKS_CLI=/path/to/databricks-1.20 uv run --with databricks-sdk --with pyyaml python bundles/workspace-notebooks/tests/test_deploy_offline.py
```

It passes with databricks-sdk 0.169 on Python 3.10, and CLI 1.26. `deploy.py` hasn't been run against a real
workspace yet.
