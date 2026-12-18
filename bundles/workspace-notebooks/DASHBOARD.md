# AIR GPU usage dashboard

A Lakeview dashboard of the reserved AIR GPU capacity. It shows who used the flat reservation, the GPU-hours by
team, use case, workload and usage policy, and the peak nodes per day.

The dashboard reads the tables that the notebook `utils/billing/reserved_gpu_attribution` builds in its scratch
schema. It does no attribution of its own, so it shows the same numbers as the notebook. This bundle deploys and
publishes it with the notebooks: see [README.md](README.md).

## Before you open it

1. Run the notebook `reserved_gpu_attribution` to the end. It writes the `v_*` tables to the schema that you set in
   `A0 · scratch schema`.
2. Deploy with the catalog and the schema of that scratch schema:
   `deploy.py deploy -p <profile> --var warehouse_id=<id> --var catalog=<catalog> --var schema=<schema>`.
3. To refresh the numbers, run the notebook again. The dashboard reads the tables each time it loads.

If you deploy without `catalog` and `schema`, the dashboard has placeholder names and its widgets show an error.
Type the two names in the **Catalog** and **Schema** boxes at the top of each page. `databricks bundle deploy`
cannot set them, so use the boxes after a CLI deploy.

## What it shows

- **Share of the reservation**: the reservation, the GPU-hours that were used, and the part that nobody used. A
  bar per day adds up to the reservation of that day, divided by team. Two tables give the GPU-hours and the share
  of each team and each use case.
- **Usage**: reserved GPU-hours per day by team, by use case and by workload (jobs and notebooks), and the totals
  by usage policy and by user. Filters: team, use case, workload and usage policy.
- **Peak nodes**: the largest number of nodes held at one moment of each day, for the pool and for each team, use
  case and user.
- **Attribution quality**: how the notebook found the use case and the team of each GPU-hour.
- **Job wait**: the time that the notebook took out of the job runs because they waited for a free node.

## How the numbers are made

The notebook's header and its A4 and A7 sections have the details. In short:

- **The reservation is flat.** It is `reserved_gpus` for every hour between `since` and `until` (`v_params`). The
  bill does not change with the usage.
- **GPU-hours are the time on the nodes multiplied by the GPUs.** The dashboard spreads the time of a job run or a
  notebook session over the days that it spans.
- **A job run does not count while it waits for a node.** The Jobs execution time starts when the run is submitted.
  The notebook removes the time when the reservation had no free node for the run (`A4 · v_job_holds`). So the
  runs and the notebook sessions never count more nodes than the reservation has, and a team is not charged for
  nodes that it did not have.
- **Tables:** `v_params`, `v_unit_intervals`, `v_daily_peaks` and `v_attributed`. The datasets are in
  `utils/billing/reserved_gpu_dashboard.sql`.

## Things to know

- **Viewers need SELECT on the scratch schema.** The dashboard is published without embedded credentials, so each
  viewer queries as themselves. To change that, set `embed_credentials` in `databricks.yml`.
- **The dashboard is as new as the last run of the notebook.** It does not read the system tables.
- **Each page has its own Catalog and Schema boxes.** A change on one page does not change the other pages.
- **Days are in the time zone of the SQL warehouse** (UTC by default). The peaks use the days of the notebook's
  session.
- **Deploys overwrite.** Edits made to the dashboard in the workspace are replaced on the next deploy. Clone it in
  the workspace before you change it.
- **`utils/billing/air_gpu_usage.sql` does not feed the dashboard now.** It is an older query that reads the
  system tables for all AIR usage, on-demand included. It does not remove the wait time of job runs.

To change the dashboard, or for how it's tested, see [README.md](README.md).
