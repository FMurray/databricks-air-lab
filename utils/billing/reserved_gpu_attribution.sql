-- Databricks notebook source
-- MAGIC %md
-- MAGIC # Reserved GPU attribution: DBUs per usage policy
-- MAGIC
-- MAGIC Attributes reserved serverless GPU (AIR guaranteed capacity) DBUs to the usage policy each job run or
-- MAGIC interactive notebook session was launched with. Teams map to policies through the policy's custom tags. Run the
-- MAGIC cells top to bottom in one session, in the reservation's workspace. Each block is a `v_*` table, followed by a
-- MAGIC select over it.
-- MAGIC
-- MAGIC Part A is the load-bearing chain for jobs: job task -> reserved accelerator -> run -> policy (A1-A3).
-- MAGIC The "Minimum viable check" right after A2's `v_task_runs` runs the jobs chain in two queries.
-- MAGIC Part N does the same for notebooks: attach session -> reserved (by elimination) -> policy (N1-N3); its
-- MAGIC sources and inferences are in its own header. A4-A6 then take tags and DBUs for jobs and notebooks together,
-- MAGIC and A7 the peak concurrent nodes per day (pool, use case, user, team).
-- MAGIC Part B is context (the reserved bill) and can wait.
-- MAGIC Part C checks the wait that A4 removes against the MLflow system tables. The other parts do not need it.
-- MAGIC
-- MAGIC **No workspace filter.** System tables aren't scoped to the workspace you query them from: `system.billing.usage`
-- MAGIC is account-wide, and `system.access.audit` covers the account's workspaces in the region. If the account has
-- MAGIC other workspaces, add `workspace_id = <id>` to the `system.*` reads.
-- MAGIC
-- MAGIC How the chain works:
-- MAGIC - Reserved billing rows are per node with no job or policy, so DBUs are GPU-hold-hours x a DBU rate (param),
-- MAGIC   not a join to the bill.
-- MAGIC - The compute spec is per task, so runs are matched per (job, task_key). Non-AIR tasks in the same job aren't charged.
-- MAGIC - Reserved jobs are identified from audit events whose tasks name the accelerator. Policy history is read from all
-- MAGIC   jobs events for those jobs, so a policy-only `update` (no ai_runtime_task in the request) isn't missed.
-- MAGIC - Policy is as of run start. `create` / `reset` / `submitRun` set the policy, including setting none. An `update`
-- MAGIC   with no policy field leaves it unchanged. One-time runs (submitRun) match on run ID with no time condition,
-- MAGIC   because the audit event is logged after the run is created.
-- MAGIC - NULL policy = no explicit policy in audit. The job's effective policy was then set by an admin or inferred from
-- MAGIC   the run_as identity's accessible policies (jobs.proto, effective_usage_policy_id). It is not in any system
-- MAGIC   table; `databricks jobs get <job_id>` returns the current value.
-- MAGIC - GPU-hold time: per a code reading (not verified hands-on), a workload holds its GPUs from allocation to release,
-- MAGIC   and held GPUs, busy or idle, count against the reservation so other workloads queue (ai-scheduler
-- MAGIC   GuaranteedCapacityReconciler). Timeline periods start at task-run creation, so the period span includes
-- MAGIC   queue/admission wait. setup / execution / cleanup_duration_seconds are the run's totals repeated on every
-- MAGIC   hourly row, so they're taken once per run, not summed. `hold_basis` picks the measure; A2b shows all three.
-- MAGIC - The wait for a node: per the same code reading, the Jobs execution time of an AIR task starts when the run is
-- MAGIC   submitted. A run that waits for a free node reads RUNNING, and the timeline counts that time. A4 · v_job_holds
-- MAGIC   removes it, so that the job runs and the notebook holds never count more nodes than the reservation has.
-- MAGIC - Don't use job_run_timeline.queue_duration_seconds: the public schema documents it as queue time, but the
-- MAGIC   system-table pipeline fills it from cleanupSec, and run_duration_seconds counts cleanup twice.
-- MAGIC
-- MAGIC **Scan cost.** Audit and timeline filters are literals in the `WHERE` clause (not taken from `v_params`) so they
-- MAGIC prune files. Keep them in sync with `v_params`. Each stage is a table, so each system-table read happens once per
-- MAGIC run, not once per reference.
-- MAGIC
-- MAGIC **Charts.** A cell with 'chart' in its title draws the table above it, or shows how the stage above it works.
-- MAGIC The chart cells are SQL. They draw bars and timelines with block characters in the result table, so they run
-- MAGIC on a SQL warehouse. A chart cell reads only the tables above it, and it changes no table.
-- MAGIC
-- MAGIC The cell before a chart says how to read it. Four of those cells have a figure. A figure shows example data,
-- MAGIC not the data of this workspace.
-- MAGIC
-- MAGIC The characters in the charts:
-- MAGIC - `█`: a job run on its nodes.
-- MAGIC - `▓`: a notebook hold.
-- MAGIC - `▄`: the idle timeout at the end of a notebook hold.
-- MAGIC - `▀`: a record of activity, such as audit events.
-- MAGIC - `▒`: time or hours that do not count. Examples: a run that waits, hours with no policy.
-- MAGIC - `░`: nothing. No unit is there, or no unit held the capacity.
-- MAGIC
-- MAGIC The charts of A7c to A7e are different. There, a darker character is a higher peak.
-- MAGIC
-- MAGIC **Resuming.** To resume, run `A0 · scratch schema`, then continue from any cell whose input tables exist (`A0a`
-- MAGIC lists them). Tables don't refresh: after changing `v_params` or any stage, rerun every cell below it. Run in a
-- MAGIC fresh session: a session that ran the old temp-view version still has temp views with the same names, and they
-- MAGIC take precedence over the tables.

-- COMMAND ----------

-- MAGIC %md
-- MAGIC # Part A: jobs -> policy -> DBUs
-- MAGIC ## A0. Parameters
-- MAGIC Stage tables are created in the scratch schema set by `A0 · scratch schema`. `A0a` lists the `v_*` tables
-- MAGIC already built.
-- MAGIC `until = current_timestamp()` is frozen when `v_params` is built, not at each run. For a new `until`, rebuild
-- MAGIC `v_params` and every cell below it.
-- MAGIC
-- MAGIC `dbus_per_gpu_hour` is a placeholder: fill in your DBU rate per GPU-hour before running (pricing isn't committed).
-- MAGIC GPU-hours don't depend on it; only the `dbus` columns and B2's burn-rate filter do.

-- COMMAND ----------

-- DBTITLE 1,A0 · scratch schema
-- Dedicated schema: the v_* stage tables are dropped and rebuilt by CREATE OR REPLACE.
USE CATALOG <catalog>;
USE SCHEMA <schema>;

-- COMMAND ----------

-- DBTITLE 1,A0a. Stage tables present
SHOW TABLES LIKE 'v_*'

-- COMMAND ----------

-- DBTITLE 1,A0 · v_params
CREATE OR REPLACE TABLE v_params AS
SELECT
  TIMESTAMP '2026-08-03 19:00:00 UTC' AS since,                -- runs starting at or after (UTC); reservation start
  current_timestamp()                 AS until,                -- runs starting before
  'GPU_8xH100'                        AS accelerator,          -- reserved accelerator type
  <dbus_per_gpu_hour>                 AS dbus_per_gpu_hour,    -- REQUIRED: your DBU rate per GPU-hour (not committed)
  'execution'                         AS hold_basis,           -- 'execution' | 'setup_execution_cleanup' | 'span'
  90                                  AS policy_lookback_days, -- days of policy billing rows read for tags
  160                                 AS reserved_gpus,        -- the reservation: nodes x GPUs per node (A4, A7, Part B)
  'idle_timeout'                      AS nb_hold_basis,        -- notebooks: 'idle_timeout' | 'activity' (N1)
  60                                  AS nb_idle_timeout_min,  -- notebooks: AIR session idle timeout, minutes
  8                                   AS nb_gpus               -- notebooks: GPUs per session (one node)

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## A1. AIR task specs from audit
-- MAGIC `v_jobs_audit`: the one audit read. Every jobs create / reset / update / submitRun event since the spec
-- MAGIC lookback date. `job_key` is the job ID (`key_type = 'job'`) or, for submitRun, the run ID (`key_type = 'run'`).
-- MAGIC
-- MAGIC **Spec lookback:** a job whose last create / reset / update predates the `event_date` literal has no spec and
-- MAGIC drops out of everything. Widen it until the Minimum viable check's `gpu_hours` stop growing. Audit keeps
-- MAGIC about a year.
-- MAGIC
-- MAGIC `v_job_task_specs`: one row per (event, task) for every job that has ever had an ai_runtime_task, so a later
-- MAGIC change that removes the AIR task is seen. Non-AIR tasks in those requests are kept (ai_runtime_task NULL).
-- MAGIC `accelerator_count` is total GPUs across all nodes. Events with no parseable tasks (e.g. an `update` that only
-- MAGIC changes the policy) are kept with task_key NULL.

-- COMMAND ----------

-- DBTITLE 1,A1 · v_jobs_audit
CREATE OR REPLACE TABLE v_jobs_audit AS
SELECT
  a.event_time,
  a.action_name,
  a.user_identity.email AS actor,
  IF(a.action_name = 'submitRun', 'run', 'job') AS key_type,
  IF(a.action_name = 'submitRun',
     get_json_object(a.response.result, '$.run_id'),
     COALESCE(a.request_params['job_id'], get_json_object(a.response.result, '$.job_id'))) AS job_key,
  COALESCE(a.request_params['tasks'],
           get_json_object(a.request_params['new_settings'], '$.tasks'))               AS tasks_json,
  COALESCE(a.request_params['usage_policy_id'],
           a.request_params['budget_policy_id'],
           get_json_object(a.request_params['new_settings'], '$.usage_policy_id'),
           get_json_object(a.request_params['new_settings'], '$.budget_policy_id'))    AS policy_id,
  to_json(a.request_params) LIKE concat('%', p.accelerator, '%')                       AS mentions_accelerator
FROM system.access.audit a
CROSS JOIN v_params p
WHERE a.event_date >= DATE '2026-02-01'  -- spec lookback (literal)
  AND a.service_name = 'jobs'
  AND a.action_name IN ('create', 'reset', 'update', 'submitRun')

-- COMMAND ----------

-- DBTITLE 1,A1 · v_job_task_specs
CREATE OR REPLACE TABLE v_job_task_specs AS
WITH ev_all AS (
  SELECT event_time, action_name, actor, key_type, job_key, tasks_json, mentions_accelerator
  FROM v_jobs_audit
),
-- Jobs that ever had an AIR task; all their spec events are kept, so removing the AIR task is seen.
air_keys AS (
  SELECT DISTINCT key_type, job_key FROM ev_all WHERE tasks_json LIKE '%ai_runtime_task%'
),
ev AS (
  SELECT e.* FROM ev_all e JOIN air_keys k USING (key_type, job_key)
)
SELECT
  ev.event_time,
  ev.action_name,
  ev.actor,
  ev.key_type,
  ev.job_key,
  ev.mentions_accelerator,
  t.task_key,
  t.ai_runtime_task,
  COALESCE(t.ai_runtime_task LIKE concat('%', p.accelerator, '%'), false) AS is_reserved_accelerator,
  try_cast(regexp_extract(t.ai_runtime_task, '"accelerator_count"\\s*:\\s*"?(\\d+)', 1) AS INT) AS gpus
FROM ev
CROSS JOIN v_params p
LATERAL VIEW OUTER explode(
  from_json(ev.tasks_json, 'array<struct<task_key:string,ai_runtime_task:string>>')) x AS t
WHERE ev.job_key IS NOT NULL

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A1a. Specs by accelerator and GPU count

-- COMMAND ----------

-- DBTITLE 1,A1a. Specs by accelerator and GPU count
SELECT key_type, is_reserved_accelerator, gpus,
       COUNT(DISTINCT job_key)           AS jobs,
       COUNT(DISTINCT job_key, task_key) AS tasks,
       COUNT(*)                          AS events,
       MIN(event_time)                   AS first_event,
       MAX(event_time)                   AS last_event
FROM v_job_task_specs
WHERE ai_runtime_task IS NOT NULL
GROUP BY ALL
ORDER BY is_reserved_accelerator DESC, jobs DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A1b. Events that name the accelerator without parsed tasks
-- MAGIC Truncated or differently shaped request_params.

-- COMMAND ----------

-- DBTITLE 1,A1b. Events that name the accelerator without parsed tasks
SELECT action_name, key_type,
       COUNT(*)                AS events,
       COUNT(DISTINCT job_key) AS jobs,
       MIN(event_time)         AS first_event,
       MAX(event_time)         AS last_event
FROM v_job_task_specs
WHERE mentions_accelerator AND task_key IS NULL
GROUP BY ALL

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## A2. Task runs
-- MAGIC `v_task_runs`: every task run of a job in A1, one row per task run (`run_id`). The timeline's lower bound is
-- MAGIC `since` minus 7 days (literal), so runs that started just before an hourly slice aren't cut off; the window
-- MAGIC itself is applied on `run_start` later.

-- COMMAND ----------

-- DBTITLE 1,A2 · v_task_runs
CREATE OR REPLACE TABLE v_task_runs AS
SELECT
  t.job_id,
  t.job_run_id,
  t.run_id,
  t.task_key,
  MIN(t.period_start_time)          AS run_start,
  MAX(t.period_end_time)            AS run_end,
  MAX(t.result_state)               AS result_state,
  MAX(t.setup_duration_seconds)     AS setup_s,     -- run totals, not split per slice
  MAX(t.execution_duration_seconds) AS execution_s,
  MAX(t.cleanup_duration_seconds)   AS cleanup_s
FROM system.lakeflow.job_task_run_timeline t
LEFT JOIN (SELECT DISTINCT job_key FROM v_job_task_specs WHERE key_type = 'job') kj ON kj.job_key = t.job_id
LEFT JOIN (SELECT DISTINCT job_key FROM v_job_task_specs WHERE key_type = 'run') kr ON kr.job_key = t.job_run_id
WHERE t.period_start_time >= TIMESTAMP '2026-07-27 19:00:00 UTC'  -- since minus 7 days (literal)
  AND (kj.job_key IS NOT NULL OR kr.job_key IS NOT NULL)
GROUP BY 1, 2, 3, 4

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Minimum viable check
-- MAGIC The whole chain in two queries, on `v_job_task_specs` and `v_task_runs` only. Cruder than the full chain:
-- MAGIC the spec isn't matched as of run start, a `reset` that clears the policy isn't seen, and hold time is
-- MAGIC execution only.
-- MAGIC
-- MAGIC ### MVP-1. Reserved GPU-hours and DBUs per policy
-- MAGIC NULL row = no policy found in audit.

-- COMMAND ----------

-- DBTITLE 1,MVP-1 · v_mvp
CREATE OR REPLACE TABLE v_mvp AS
WITH runs AS (
  SELECT r.run_id, r.run_start, r.execution_s, s.key_type, s.job_key, COALESCE(s.gpus, 8) AS gpus
  FROM v_task_runs r
  CROSS JOIN v_params p
  JOIN v_job_task_specs s
    ON s.task_key = r.task_key AND s.is_reserved_accelerator
   AND ((s.key_type = 'job' AND s.job_key = r.job_id) OR (s.key_type = 'run' AND s.job_key = r.job_run_id))
  WHERE r.run_start >= p.since
  QUALIFY ROW_NUMBER() OVER (PARTITION BY r.run_id ORDER BY s.event_time DESC) = 1
),
pol AS (
  SELECT event_time, key_type, job_key, policy_id FROM v_jobs_audit
)
SELECT r.*, e.policy_id
FROM runs r
LEFT JOIN pol e
  ON e.key_type = r.key_type AND e.job_key = r.job_key AND e.policy_id IS NOT NULL
 AND (e.key_type = 'run' OR e.event_time <= r.run_start)
QUALIFY ROW_NUMBER() OVER (PARTITION BY r.run_id ORDER BY e.event_time DESC) = 1

-- COMMAND ----------

-- DBTITLE 1,MVP-1. Reserved GPU-hours and DBUs per policy
SELECT policy_id,
       COUNT(DISTINCT job_key)                                               AS jobs,
       COUNT(*)                                                              AS task_runs,
       ROUND(SUM(execution_s * gpus) / 3600.0, 1)                            AS gpu_hours,
       ROUND(SUM(execution_s * gpus) / 3600.0 * MAX(p.dbus_per_gpu_hour), 1) AS dbus
FROM v_mvp
CROSS JOIN v_params p
GROUP BY policy_id
ORDER BY gpu_hours DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### MVP-2. Custom tags on policy billing rows
-- MAGIC On those policies' own billing rows, last 90 days.

-- COMMAND ----------

-- DBTITLE 1,MVP-2. Custom tags on policy billing rows
SELECT m.policy_id,
       COUNT(u.usage_quantity)                   AS billing_rows_90d,
       max_by(u.custom_tags, u.usage_start_time) AS sample_tags
FROM (SELECT DISTINCT policy_id FROM v_mvp WHERE policy_id IS NOT NULL) m
LEFT JOIN system.billing.usage u
  ON u.usage_metadata.usage_policy_id = m.policy_id
 AND u.usage_date >= date_sub(current_date(), 90)
GROUP BY m.policy_id

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## A2 (cont.). Task runs matched to their spec as of run start
-- MAGIC `spec_match` says what the matched spec was. Only 'reserved accelerator' rows flow on. `gpus` falls back to
-- MAGIC 8 (one node) when the count wasn't found (`gpus_assumed`). `hold_s` is the GPU-hold seconds per `hold_basis`.

-- COMMAND ----------

-- DBTITLE 1,A2 · v_reserved_runs
CREATE OR REPLACE TABLE v_reserved_runs AS
WITH matched AS (
  SELECT r.*,
         s.key_type, s.job_key, s.ai_runtime_task, s.is_reserved_accelerator, s.gpus AS spec_gpus,
         s.event_time AS spec_event_time
  FROM v_task_runs r
  LEFT JOIN v_job_task_specs s
    ON s.task_key = r.task_key
   AND ((s.key_type = 'job' AND s.job_key = r.job_id AND s.event_time <= r.run_start)
     OR (s.key_type = 'run' AND s.job_key = r.job_run_id))
  QUALIFY ROW_NUMBER() OVER (PARTITION BY r.run_id ORDER BY s.event_time DESC, s.action_name) = 1
)
SELECT
  m.*,
  CASE WHEN m.spec_event_time IS NULL  THEN 'no spec event before run'
       WHEN m.ai_runtime_task IS NULL  THEN 'non-AIR task'
       WHEN m.is_reserved_accelerator  THEN 'reserved accelerator'
       ELSE                                 'other accelerator' END       AS spec_match,
  COALESCE(m.spec_gpus, 8)                                               AS gpus,
  m.spec_gpus IS NULL                                                    AS gpus_assumed,
  TIMESTAMPDIFF(SECOND, m.run_start, m.run_end)                          AS span_s,
  CASE p.hold_basis
    WHEN 'execution'               THEN m.execution_s
    WHEN 'setup_execution_cleanup' THEN COALESCE(m.setup_s, 0) + COALESCE(m.execution_s, 0) + COALESCE(m.cleanup_s, 0)
    WHEN 'span'                    THEN TIMESTAMPDIFF(SECOND, m.run_start, m.run_end)
  END                                                                    AS hold_s
FROM matched m
CROSS JOIN v_params p
WHERE m.run_start >= p.since AND m.run_start < p.until

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A2a. Task runs by spec match

-- COMMAND ----------

-- DBTITLE 1,A2a. Task runs by spec match
SELECT spec_match, key_type,
       COUNT(DISTINCT job_key)        AS jobs,
       COUNT(DISTINCT task_key)       AS task_keys,
       COUNT(*)                       AS task_runs,
       SUM(IF(gpus_assumed, 1, 0))    AS runs_gpus_assumed,
       ROUND(SUM(span_s) / 3600.0, 1) AS span_hours
FROM v_reserved_runs
GROUP BY ALL
ORDER BY task_runs DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A2b. GPU-hold measures by result state
-- MAGIC The three hold measures side by side.

-- COMMAND ----------

-- DBTITLE 1,A2b. GPU-hold measures by result state
SELECT result_state,
       COUNT(*)                                   AS task_runs,
       SUM(IF(execution_s IS NULL, 1, 0))         AS runs_no_durations,
       ROUND(SUM(setup_s     * gpus) / 3600.0, 1) AS setup_gpu_hours,
       ROUND(SUM(execution_s * gpus) / 3600.0, 1) AS execution_gpu_hours,
       ROUND(SUM(cleanup_s   * gpus) / 3600.0, 1) AS cleanup_gpu_hours,
       ROUND(SUM(span_s      * gpus) / 3600.0, 1) AS span_gpu_hours,
       ROUND(percentile(setup_s, 0.5), 0)         AS p50_setup_s,
       ROUND(percentile(setup_s, 0.95), 0)        AS p95_setup_s
FROM v_reserved_runs
WHERE spec_match = 'reserved accelerator'
GROUP BY ALL
ORDER BY task_runs DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A2b chart. What each hold measure counts
-- MAGIC One row for each of the 12 runs with the most GPU-hours. The bar in `span of the run` goes from the first
-- MAGIC timeline period of the run to its last period. That length is the span. The longest span is 40 characters.
-- MAGIC - `█`: the execution clock. The bar puts the end of the execution at the start of the cleanup, as A4 does.
-- MAGIC - `▒`: the setup clock at the start of the bar, and the cleanup clock at its end.
-- MAGIC - `░`: time in the span that no clock counts.
-- MAGIC
-- MAGIC The last three columns give the GPU-hours of the run under each hold measure. `hold_basis` in `v_params` names
-- MAGIC the measure that the notebook uses. The table above has the totals of all runs.
-- MAGIC
-- MAGIC For an AIR task, the execution clock starts at the submission of the run. So the execution time has the wait
-- MAGIC for a node in it. A4 · v_job_holds takes that wait out.

-- COMMAND ----------

-- DBTITLE 1,A2b chart. What each hold measure counts
WITH top AS (
  SELECT run_id, gpus, result_state, span_s,
         COALESCE(setup_s, 0) AS setup_s, execution_s, COALESCE(cleanup_s, 0) AS cleanup_s
  FROM v_reserved_runs
  WHERE spec_match = 'reserved accelerator' AND execution_s IS NOT NULL AND span_s > 0
  ORDER BY span_s * gpus DESC, run_id
  LIMIT 12
),
len AS (
  -- the length of each part in characters. The longest span is 40 characters.
  SELECT t.*,
         CAST(ROUND(t.span_s / s.s_per_char) AS INT)                       AS n_span,
         CAST(ROUND(LEAST(t.setup_s, t.span_s) / s.s_per_char) AS INT)     AS n_setup,
         CAST(ROUND(LEAST(t.cleanup_s, t.span_s) / s.s_per_char) AS INT)   AS n_cleanup,
         CAST(ROUND(GREATEST(t.span_s - t.setup_s - t.execution_s - t.cleanup_s, 0) / s.s_per_char) AS INT)
                                                                           AS n_no_clock
  FROM top t
  CROSS JOIN (SELECT MAX(span_s) / 40.0 AS s_per_char FROM top) s
),
pos AS (
  -- the execution has the rest of the span, so the parts add up to the length of the span
  SELECT l.*, GREATEST(n_span - n_setup - n_cleanup - n_no_clock, 0) AS n_execution
  FROM len l
)
SELECT run_id, gpus, result_state,
       ROUND(span_s / 3600.0, 1)                                     AS span_hours,
       ROUND(setup_s / 3600.0, 2)                                    AS setup_hours,
       ROUND(execution_s / 3600.0, 1)                                AS execution_hours,
       ROUND(cleanup_s / 3600.0, 2)                                  AS cleanup_hours,
       concat(repeat('▒', n_setup),       -- the setup starts the span
              repeat('░', n_no_clock),    -- then the time that no clock counts
              repeat('█', n_execution),   -- the execution ends where the cleanup starts, as in A4
              repeat('▒', n_cleanup))                                AS `span of the run`,
       ROUND(execution_s * gpus / 3600.0, 1)                         AS execution_gpu_hours,
       ROUND((setup_s + execution_s + cleanup_s) * gpus / 3600.0, 1) AS setup_execution_cleanup_gpu_hours,
       ROUND(span_s * gpus / 3600.0, 1)                              AS span_gpu_hours
FROM pos
ORDER BY span_s * gpus DESC, run_id

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## A3. Policy per run
-- MAGIC Each reserved run takes the latest policy-setting jobs event at or before its start (one-time runs: their
-- MAGIC submitRun). Events come from `v_jobs_audit`, with no ai_runtime_task filter.

-- COMMAND ----------

-- DBTITLE 1,A3 · v_job_policy_events
CREATE OR REPLACE TABLE v_job_policy_events AS
SELECT event_time, action_name, actor, key_type, job_key, policy_id
FROM v_jobs_audit

-- COMMAND ----------

-- DBTITLE 1,A3 · v_run_policy
CREATE OR REPLACE TABLE v_run_policy AS
SELECT r.*,
       e.policy_id,
       e.action_name AS policy_action,
       e.event_time  AS policy_event_time,
       e.actor       AS policy_actor
FROM v_reserved_runs r
LEFT JOIN v_job_policy_events e
  ON e.key_type = r.key_type
 AND e.job_key  = r.job_key
 AND (e.key_type = 'run' OR e.event_time <= r.run_start)
 AND (e.action_name IN ('create', 'reset', 'submitRun') OR e.policy_id IS NOT NULL)
WHERE r.spec_match = 'reserved accelerator'
QUALIFY ROW_NUMBER() OVER (PARTITION BY r.run_id ORDER BY e.event_time DESC, e.action_name) = 1

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A3a. Which jobs actions log a policy
-- MAGIC For the jobs in A1. The audit docs list create / submitRun params without a policy field.

-- COMMAND ----------

-- DBTITLE 1,A3a. Which jobs actions log a policy
SELECT e.action_name,
       COUNT(*)                  AS events,
       COUNT(e.policy_id)        AS events_with_policy,
       COUNT(DISTINCT e.job_key) AS jobs
FROM v_job_policy_events e
JOIN (SELECT DISTINCT key_type, job_key FROM v_job_task_specs) k USING (key_type, job_key)
GROUP BY 1
ORDER BY 1

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A3b. Runs per policy
-- MAGIC Which audit actions carry the policy is A3a.

-- COMMAND ----------

-- DBTITLE 1,A3b. Runs per policy
SELECT policy_id,
       COUNT(DISTINCT job_key)               AS jobs,
       COUNT(*)                              AS task_runs,
       ROUND(SUM(hold_s * gpus) / 3600.0, 1) AS gpu_hours
FROM v_run_policy
GROUP BY ALL
ORDER BY policy_id NULLS FIRST, gpu_hours DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A3c. Jobs with no explicit policy in audit
-- MAGIC Look up `effective_usage_policy_id` with `databricks jobs get <job_id>`.

-- COMMAND ----------

-- DBTITLE 1,A3c. Jobs with no explicit policy in audit
SELECT key_type, job_key,
       COUNT(*)                              AS task_runs,
       ROUND(SUM(hold_s * gpus) / 3600.0, 1) AS gpu_hours,
       MIN(run_start)                        AS first_run,
       MAX(run_start)                        AS last_run,
       collect_set(policy_actor)             AS policy_event_actors
FROM v_run_policy
WHERE policy_id IS NULL
GROUP BY ALL
ORDER BY gpu_hours DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A3d. Who ran it: GPU-hours per run-as identity and policy
-- MAGIC Jobs: `run_as` from `system.lakeflow.jobs` as
-- MAGIC of run start (the identity the run executes as). One-time runs: the submitRun caller. `policy_actor` is not
-- MAGIC this: it's whoever made the audit event that set the policy (e.g. the last person to edit the job).

-- COMMAND ----------

-- DBTITLE 1,A3d. Who ran it: GPU-hours per run-as identity and policy
WITH job_run_as AS (
  SELECT r.run_id, j.run_as
  FROM v_run_policy r
  JOIN system.lakeflow.jobs j ON j.job_id = r.job_key
  WHERE r.key_type = 'job'
  -- latest job row at or before run start; else the earliest row after (jobs history starts later than audit)
  QUALIFY ROW_NUMBER() OVER (PARTITION BY r.run_id
                             ORDER BY IF(j.change_time <= r.run_start, j.change_time, NULL) DESC NULLS LAST,
                                      j.change_time) = 1
)
SELECT COALESCE(ja.run_as, IF(r.key_type = 'run', r.policy_actor, NULL)) AS run_as,
       CASE WHEN ja.run_as IS NOT NULL THEN 'job run_as'
            WHEN r.key_type = 'run'    THEN 'submitRun caller' END    AS run_as_source,
       r.policy_id,
       COUNT(DISTINCT r.job_key)                                      AS jobs,
       COUNT(*)                                                       AS task_runs,
       ROUND(SUM(r.hold_s * r.gpus) / 3600.0, 1)                      AS gpu_hours
FROM v_run_policy r
LEFT JOIN job_run_as ja USING (run_id)
GROUP BY ALL
ORDER BY gpu_hours DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC # Part N: notebooks -> policy
-- MAGIC Interactive notebooks attached to serverless GPU. Unlike jobs, no audit event names the accelerator or the
-- MAGIC policy, so two links in this chain are inferred, and the checks after each block test them on first run.
-- MAGIC Sources, per a code reading of the notebook webapp (not verified hands-on), and the docs where noted:
-- MAGIC - `notebook.attachNotebook` request_params are only `notebookId`, `clusterId`, `path`. For an AIR attach,
-- MAGIC   `clusterId` is the AIR session ID, shaped `MMDD-HHMMSS-xxxxxxxx-cnx`.
-- MAGIC - The accelerator and usage policy are chosen in the notebook's Environment panel and stored on the notebook.
-- MAGIC   Changing them logs `modifyNotebook` with no values, and a policy auto-selected at attach isn't audited.
-- MAGIC - `notebook.submitCommand` (standard audit, per the docs: `notebookId`, `commandId`, `clusterId`,
-- MAGIC   `commandLanguage`) is logged when a cell is submitted. It has no duration, so a long cell looks like a gap.
-- MAGIC - `notebook.runCommand` (verbose audit logs only) is logged when a command ends, with `executionTime`, so the
-- MAGIC   command's start is recoverable. On a first customer workspace it didn't appear for AIR sessions at all.
-- MAGIC - The GPUs are released on idle timeout (ai-scheduler default 60 minutes since last activity) or when the same
-- MAGIC   user attaches the notebook to other compute. Neither is audited.
-- MAGIC
-- MAGIC A first customer run showed two things the original model got wrong: one session ID can carry several
-- MAGIC notebooks or users, and a session ID can stay in use for days with long idle gaps. So N1 now cuts each session
-- MAGIC into **holds**: activity with no gap longer than the idle timeout. A gap longer than that means the GPUs were
-- MAGIC released, and the next command re-acquired them. Each hold counts once, split across the notebooks in it.
-- MAGIC
-- MAGIC So: **holds** come from attach and command events on AIR session IDs (N1). **Reserved** is by elimination (N2):
-- MAGIC reserved billing rows carry no notebook ID, while on-demand GPU notebook usage bills per notebook, so a hold
-- MAGIC with no per-notebook GPU billing during it ran on the reservation, on the reserved accelerator (`nb_gpus`).
-- MAGIC **Policy** (N3) is the notebook's stored policy as seen on the notebook's own billed usage (serverless CPU or
-- MAGIC on-demand GPU rows carry `usage_policy_id` and `notebook_id`), nearest to the hold start.
-- MAGIC
-- MAGIC ## N1. AIR notebook holds from audit
-- MAGIC `v_nb_audit`: the one notebook audit read. `compute_id` is `clusterId`, or else the first request param that
-- MAGIC is an AIR session ID. `submitCommand` rows can be numerous, so this is one of the slower tables to build.

-- COMMAND ----------

-- DBTITLE 1,N1 · v_nb_audit
CREATE OR REPLACE TABLE v_nb_audit AS
WITH a AS (
  SELECT a.*,
         COALESCE(a.request_params['clusterId'],
                  try_element_at(filter(map_values(a.request_params),
                                        v -> v RLIKE '^[0-9]{4}-[0-9]{6}-[a-zA-Z0-9]{1,8}-cnx$'), 1)) AS compute_id
  FROM system.access.audit a
  WHERE a.event_date >= DATE '2026-07-27'  -- since minus 7 days (literal)
    AND a.service_name = 'notebook'
    AND a.action_name IN ('attachNotebook', 'detachNotebook', 'submitCommand', 'runCommand')
)
SELECT
  workspace_id,
  event_time,
  action_name,
  user_identity.email                                   AS actor,
  request_params['notebookId']                          AS notebook_id,
  compute_id,
  request_params['path']                                AS path,
  try_cast(request_params['executionTime'] AS DOUBLE)   AS exec_s,
  COALESCE(response.status_code, 200) < 400             AS ok,
  COALESCE(compute_id RLIKE '^[0-9]{4}-[0-9]{6}-[a-zA-Z0-9]{1,8}-cnx$', false) AS is_air_session
FROM a

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N1a. Notebook events by compute ID shape
-- MAGIC Expect AIR-session attaches if anyone used GPU notebooks, and `submitCommand` rows on AIR sessions back to
-- MAGIC `since` (check `first_event`). Without commands, holds are attach + idle timeout only. `runCommand` rows on AIR
-- MAGIC sessions mean verbose audit is on and N1 can use command durations.

-- COMMAND ----------

-- DBTITLE 1,N1a. Notebook events by compute ID shape
SELECT action_name,
       CASE WHEN is_air_session         THEN 'AIR session (...-cnx)'
            WHEN compute_id IS NULL     THEN 'no clusterId'
            ELSE                             'other compute' END AS compute_kind,
       ok,
       COUNT(*)                    AS events,
       COUNT(DISTINCT notebook_id) AS notebooks,
       COUNT(DISTINCT compute_id)  AS computes,
       MIN(event_time)             AS first_event,
       MAX(event_time)             AS last_event
FROM v_nb_audit
GROUP BY ALL
ORDER BY action_name, compute_kind, ok

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N1b. Command execution time on AIR sessions
-- MAGIC Verbose audit only. N1 takes a `runCommand`'s start as its end minus `executionTime` (seconds). All 0 means no
-- MAGIC verbose commands on AIR sessions, and N1 relies on `submitCommand` (no durations; see N2d). Check the units: if `max_exec_hours` is in the thousands, the field is
-- MAGIC milliseconds and N1 needs `/ 1000`.

-- COMMAND ----------

-- DBTITLE 1,N1b. Command execution time on AIR sessions
SELECT COUNT(*)                                     AS commands,
       COUNT(exec_s)                                AS with_exec_time,
       ROUND(percentile(exec_s, 0.5), 1)            AS p50_exec_s,
       ROUND(percentile(exec_s, 0.95), 1)           AS p95_exec_s,
       ROUND(percentile(exec_s, 0.99) / 3600.0, 2)  AS p99_exec_hours,
       ROUND(MAX(exec_s) / 3600.0, 2)               AS max_exec_hours
FROM v_nb_audit
WHERE action_name = 'runCommand' AND is_air_session

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N1c. Command and detach events on AIR notebooks, by compute ID shape
-- MAGIC For notebooks that had at least one AIR attach: their command and `detachNotebook` events, grouped by the
-- MAGIC shape of `clusterId` (digits shown as 9, letters as x). If N1b is all 0, this shows whether commands on these
-- MAGIC notebooks are logged with a different compute ID, with none, or not at all. No `runCommand` rows anywhere in
-- MAGIC N1a means verbose audit logging is off, and N1 has only attaches to go on.

-- COMMAND ----------

-- DBTITLE 1,N1c. Command and detach events on AIR notebooks, by compute ID shape
WITH air_nb AS (
  SELECT DISTINCT workspace_id, notebook_id
  FROM v_nb_audit
  WHERE action_name = 'attachNotebook' AND is_air_session
)
SELECT e.action_name,
       CASE WHEN e.compute_id IS NULL THEN '<no clusterId>'
            ELSE regexp_replace(regexp_replace(e.compute_id, '[0-9]', '9'), '[a-zA-Z]', 'x') END AS compute_shape,
       e.is_air_session,
       COUNT(*)                      AS events,
       COUNT(e.exec_s)               AS with_exec_time,
       COUNT(DISTINCT e.notebook_id) AS notebooks,
       MIN(e.event_time)             AS first_event,
       MAX(e.event_time)             AS last_event
FROM v_nb_audit e
JOIN air_nb USING (workspace_id, notebook_id)
WHERE e.action_name IN ('submitCommand', 'runCommand', 'detachNotebook')
GROUP BY ALL
ORDER BY events DESC
LIMIT 30

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N1d. Audit events that name an AIR session ID (last 3 days)
-- MAGIC Every audit event, any service, with an AIR session ID (`...-cnx`) in any request param. Finds where session
-- MAGIC activity is logged if not in `notebook.runCommand`: another action, another service, or another param name.
-- MAGIC `param_keys` lists the params those events carry. Reads 3 days of `system.access.audit` without a service
-- MAGIC filter, so it's slower than the other checks; widen the window only if it comes back empty.

-- COMMAND ----------

-- DBTITLE 1,N1d. Audit events that name an AIR session ID (last 3 days)
SELECT a.service_name,
       a.action_name,
       COUNT(*)                                                                       AS events,
       COUNT(DISTINCT a.user_identity.email)                                          AS users,
       array_sort(array_distinct(flatten(collect_list(map_keys(a.request_params))))) AS param_keys,
       MIN(a.event_time)                                                              AS first_event,
       MAX(a.event_time)                                                              AS last_event
FROM system.access.audit a
WHERE a.event_date >= date_sub(current_date(), 3)
  AND exists(map_values(a.request_params), v -> v RLIKE '[0-9]{4}-[0-9]{6}-[a-zA-Z0-9]{1,8}-cnx')
GROUP BY ALL
ORDER BY events DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N1 · v_nb_sessions
-- MAGIC `v_nb_sessions`: one row per (hold, notebook, user). A **hold** is a stretch of one AIR session with no idle gap
-- MAGIC longer than `nb_idle_timeout_min`, built from successful attaches and `submitCommand`s (points) and verbose
-- MAGIC `runCommand`s (end minus `executionTime` to end). Only sessions first attached in the window count.
-- MAGIC Without `runCommand`, a cell that runs longer than the timeout looks like an idle gap and is cut short: this is
-- MAGIC a lower bound for long cells. N2d shows how much a longer gap allowance changes the total. Detach isn't activity: it doesn't
-- MAGIC release the GPUs or reset the idle timer. Columns:
-- MAGIC - `island`: the hold's number within the session. `hold_start`: its first activity.
-- MAGIC - `share`: this notebook and user's part of the hold, by command execution time, else by command count, else
-- MAGIC   an equal split. N2 charges `nb_gpus x share`, so a hold shared by several notebooks is counted once.
-- MAGIC - `ended_by_attach_at`: the first attach of any of the hold's (notebook, user) pairs to other compute after the
-- MAGIC   hold's last activity, which ends the session.
-- MAGIC - `hold_end`: per `nb_hold_basis`. 'idle_timeout' = last activity + `nb_idle_timeout_min`; 'activity' = last
-- MAGIC   activity (lower bound). Both are capped at `ended_by_attach_at` and `until`. `idle_end` is always the
-- MAGIC   idle-timeout end; N2 uses it as the hold's widest extent.
-- MAGIC
-- MAGIC A cell still running at `until` is cut short there.

-- COMMAND ----------

-- DBTITLE 1,N1 · v_nb_sessions
CREATE OR REPLACE TABLE v_nb_sessions AS
WITH sess AS (
  SELECT workspace_id, compute_id AS session_id, MIN(event_time) AS first_attach
  FROM v_nb_audit
  WHERE action_name = 'attachNotebook' AND ok AND is_air_session AND notebook_id IS NOT NULL
  GROUP BY 1, 2
),
ev AS (
  SELECT e.workspace_id, e.compute_id AS session_id, e.notebook_id, e.actor, e.action_name,
         IF(e.action_name = 'runCommand',
            timestamp_millis(unix_millis(e.event_time) - CAST(COALESCE(e.exec_s, 0) * 1000 AS BIGINT)),
            e.event_time)                                             AS start_t,
         e.event_time                                                 AS end_t,
         IF(e.action_name = 'runCommand', COALESCE(e.exec_s, 0), 0.0) AS exec_s
  FROM v_nb_audit e
  JOIN sess s ON s.workspace_id = e.workspace_id AND s.session_id = e.compute_id
  CROSS JOIN v_params p
  WHERE e.notebook_id IS NOT NULL
    AND ((e.action_name = 'attachNotebook' AND e.ok) OR e.action_name IN ('submitCommand', 'runCommand'))
    AND s.first_attach >= p.since
    AND e.event_time < p.until
),
ordered AS (
  SELECT ev.*,
         MAX(end_t) OVER (PARTITION BY workspace_id, session_id ORDER BY start_t, end_t, notebook_id, actor
                          ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_end
  FROM ev
),
numbered AS (
  -- a new hold starts when the event begins more than the idle timeout after everything before it ended
  SELECT o.*,
         SUM(IF(o.prev_end IS NULL OR o.start_t > timestampadd(MINUTE, p.nb_idle_timeout_min, o.prev_end), 1, 0))
           OVER (PARTITION BY o.workspace_id, o.session_id ORDER BY o.start_t, o.end_t, o.notebook_id, o.actor
                 ROWS UNBOUNDED PRECEDING) AS island
  FROM ordered o
  CROSS JOIN v_params p
),
isl AS (
  SELECT workspace_id, session_id, island,
         MIN(start_t)                              AS hold_start,
         MAX(end_t)                                AS last_activity,
         SUM(IF(action_name IN ('submitCommand', 'runCommand'), 1, 0)) AS hold_commands,
         SUM(exec_s)                               AS hold_exec_s,
         COUNT(DISTINCT notebook_id, actor)        AS contributors
  FROM numbered
  GROUP BY 1, 2, 3
),
contrib AS (
  SELECT workspace_id, session_id, island, notebook_id, actor,
         SUM(IF(action_name IN ('submitCommand', 'runCommand'), 1, 0)) AS commands,
         SUM(exec_s)                               AS exec_s
  FROM numbered
  GROUP BY ALL
),
ended AS (
  SELECT c.workspace_id, c.session_id, c.island, MIN(a.event_time) AS ended_by_attach_at
  FROM contrib c
  JOIN isl i USING (workspace_id, session_id, island)
  JOIN v_nb_audit a
    ON a.workspace_id = c.workspace_id
   AND a.notebook_id  = c.notebook_id
   AND a.actor        = c.actor
   AND a.action_name  = 'attachNotebook' AND a.ok
   AND a.compute_id  <> c.session_id
   AND a.event_time  >= i.last_activity
  GROUP BY 1, 2, 3
),
paths AS (
  SELECT workspace_id, notebook_id, max_by(path, event_time) AS path
  FROM v_nb_audit
  WHERE path IS NOT NULL
  GROUP BY 1, 2
)
SELECT
  c.workspace_id, c.notebook_id, pa.path, c.actor, c.session_id, c.island,
  i.hold_start, i.contributors, c.commands, i.hold_commands, c.exec_s, i.hold_exec_s,
  COALESCE(c.exec_s / NULLIF(i.hold_exec_s, 0), c.commands / NULLIF(i.hold_commands, 0),
           1.0 / i.contributors)                                                       AS share,
  i.last_activity, d.ended_by_attach_at,
  LEAST(p.until, COALESCE(d.ended_by_attach_at, p.until), i.last_activity)              AS activity_end,
  LEAST(p.until, COALESCE(d.ended_by_attach_at, p.until),
        timestampadd(MINUTE, p.nb_idle_timeout_min, i.last_activity))                   AS idle_end,
  CASE p.nb_hold_basis
    WHEN 'activity'     THEN LEAST(p.until, COALESCE(d.ended_by_attach_at, p.until), i.last_activity)
    WHEN 'idle_timeout' THEN LEAST(p.until, COALESCE(d.ended_by_attach_at, p.until),
                                   timestampadd(MINUTE, p.nb_idle_timeout_min, i.last_activity))
  END                                                                                   AS hold_end
FROM contrib c
JOIN isl i USING (workspace_id, session_id, island)
LEFT JOIN ended d USING (workspace_id, session_id, island)
LEFT JOIN paths pa USING (workspace_id, notebook_id)
CROSS JOIN v_params p

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N1 chart. From audit events to holds
-- MAGIC ![Example: the holds that N1 makes from the audit events of four sessions](./figures/n1_events_to_holds.png)
-- MAGIC
-- MAGIC The figure shows example data. The cell below draws the same from the tables of this workspace. It shows how
-- MAGIC N1 makes holds from the audit events of a session. It draws one day for each of up to four sessions. The
-- MAGIC column `example` says why the cell picked the session. To draw a session of your choice, put its ID in `cfg`
-- MAGIC at the top of the cell.
-- MAGIC
-- MAGIC How to read the result. One character is 30 minutes, and the four time columns are the four quarters of the
-- MAGIC day.
-- MAGIC - The line 'events' has `▀` for each half hour with one or more events. An event is an attach or a command.
-- MAGIC - Each line below it is one hold. `▓` goes from the first event of the hold to its last event. `▄` is the idle
-- MAGIC   timeout: the session keeps its node for `nb_idle_timeout_min` after the last event.
-- MAGIC - `minutes_with_no_event_before` is the time from the last event of the hold before it to the first event of
-- MAGIC   this hold. It is longer than the idle timeout, so the first event of this hold starts a new hold.
-- MAGIC - `attach_to_other_compute` has a time when the notebook attached to other compute before the end of the idle
-- MAGIC   timeout. That attach ends the hold.
-- MAGIC
-- MAGIC The audit has no end time for a command. So a cell that runs for longer than the timeout looks like a gap.

-- COMMAND ----------

-- DBTITLE 1,N1 chart. From audit events to holds
WITH cfg AS (
  SELECT CAST(NULL AS STRING) AS session_id   -- to draw one session, put its ID here in place of NULL
),
h AS (
  -- one row for each hold, with the time with no event before it
  SELECT x.*,
         TIMESTAMPDIFF(MINUTE, LAG(x.last_event) OVER (PARTITION BY x.session_id ORDER BY x.island), x.first_event)
           AS minutes_with_no_event_before,
         IF(x.ended_by_attach_at < timestampadd(MINUTE, p.nb_idle_timeout_min, x.last_event),
            x.ended_by_attach_at, NULL) AS attach_to_other_compute
  FROM (
    SELECT session_id, island, MIN(hold_start) AS first_event, MAX(last_activity) AS last_event,
           MAX(hold_end) AS hold_end, MAX(ended_by_attach_at) AS ended_by_attach_at,
           MAX(contributors) AS notebooks_and_users, MAX(hold_commands) AS commands
    FROM v_nb_sessions
    GROUP BY 1, 2
  ) x
  CROSS JOIN v_params p
),
d AS (
  -- one row for each session and day
  SELECT session_id, to_date(first_event) AS day,
         COUNT(*)                                             AS holds,
         SUM(commands)                                        AS commands,
         MAX(notebooks_and_users)                             AS shared,
         COUNT(attach_to_other_compute)                       AS cut,
         MAX(TIMESTAMPDIFF(SECOND, first_event, hold_end))    AS longest_s
  FROM h
  GROUP BY 1, 2
),
picks AS (
  -- the examples: one day of up to four sessions. If cfg names a session: the day of that session with the most holds.
  (SELECT 0 AS n, 'the session of cfg' AS why, d.session_id, d.day
   FROM d JOIN cfg c ON c.session_id = d.session_id
   ORDER BY d.holds DESC, d.day LIMIT 1)
  UNION ALL
  (SELECT 1, 'most holds in a day', d.session_id, d.day
   FROM d CROSS JOIN cfg c WHERE c.session_id IS NULL
   ORDER BY d.holds DESC, d.commands DESC, d.session_id, d.day LIMIT 1)
  UNION ALL
  (SELECT 2, 'shared hold', d.session_id, d.day
   FROM d CROSS JOIN cfg c WHERE c.session_id IS NULL AND d.shared > 1
   ORDER BY d.commands DESC, d.session_id, d.day LIMIT 1)
  UNION ALL
  (SELECT 3, 'ended by an attach', d.session_id, d.day
   FROM d CROSS JOIN cfg c WHERE c.session_id IS NULL AND d.cut > 0
   ORDER BY d.commands DESC, d.session_id, d.day LIMIT 1)
  UNION ALL
  (SELECT 4, 'longest hold', d.session_id, d.day
   FROM d CROSS JOIN cfg c WHERE c.session_id IS NULL
   ORDER BY d.longest_s DESC, d.session_id, d.day LIMIT 1)
),
ex AS (
  SELECT session_id, day, MIN(n) AS n,
         array_join(transform(array_sort(collect_list(struct(n, why))), x -> x.why), '; ') AS example
  FROM picks
  GROUP BY 1, 2
),
slots AS (
  -- the 48 half hours of each example day
  SELECT e.session_id, e.day, x.i,
         timestampadd(MINUTE, 30 * x.i, CAST(e.day AS TIMESTAMP))       AS slot_start,
         timestampadd(MINUTE, 30 * (x.i + 1), CAST(e.day AS TIMESTAMP)) AS slot_end
  FROM ex e
  CROSS JOIN (SELECT explode(sequence(0, 47)) AS i) x
),
cells AS (
  -- line 0 has the events: ▀ is a half hour with one or more events
  SELECT s.session_id, s.day, 0 AS line, s.i, IF(COUNT(a.event_time) > 0, '▀', '░') AS c
  FROM slots s
  LEFT JOIN v_nb_audit a
    ON a.compute_id = s.session_id AND a.notebook_id IS NOT NULL
   AND ((a.action_name = 'attachNotebook' AND a.ok) OR a.action_name IN ('submitCommand', 'runCommand'))
   AND a.event_time >= s.slot_start AND a.event_time < s.slot_end
  GROUP BY 1, 2, 3, 4
  UNION ALL
  -- one line for each hold: ▓ from its first event to its last event, ▄ the idle timeout after the last event
  SELECT s.session_id, s.day, h.island, s.i,
         CASE WHEN h.first_event < s.slot_end AND h.last_event >= s.slot_start THEN '▓'
              WHEN h.last_event < s.slot_end AND h.hold_end > s.slot_start     THEN '▄'
              ELSE '░' END
  FROM slots s
  JOIN h ON h.session_id = s.session_id
        AND h.first_event < timestampadd(DAY, 1, CAST(s.day AS TIMESTAMP)) AND h.hold_end > CAST(s.day AS TIMESTAMP)
),
drawn AS (
  SELECT session_id, day, line, array_join(transform(array_sort(collect_list(struct(i, c))), x -> x.c), '') AS t
  FROM cells
  GROUP BY 1, 2, 3
)
SELECT e.example, w.session_id, w.day,
       IF(w.line = 0, 'events', concat('hold ', w.line))     AS line,
       substr(w.t, 1, 12)                                    AS `00:00 to 06:00`,
       substr(w.t, 13, 12)                                   AS `06:00 to 12:00`,
       substr(w.t, 25, 12)                                   AS `12:00 to 18:00`,
       substr(w.t, 37, 12)                                   AS `18:00 to 24:00`,
       h.minutes_with_no_event_before,
       date_format(h.first_event, 'MM-dd HH:mm')             AS first_event,
       date_format(h.last_event, 'MM-dd HH:mm')              AS last_event,
       date_format(h.hold_end, 'MM-dd HH:mm')                AS hold_end,
       date_format(h.attach_to_other_compute, 'MM-dd HH:mm') AS attach_to_other_compute,
       h.notebooks_and_users
FROM drawn w
JOIN ex e ON e.session_id = w.session_id AND e.day = w.day
LEFT JOIN h ON h.session_id = w.session_id AND h.island = w.line
ORDER BY e.n, w.session_id, w.day, w.line

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## N2. Reserved holds, by elimination
-- MAGIC `v_nb_gpu_billing`: non-reserved serverless GPU / AIR billing rows (both schemas, as in B2). On-demand GPU
-- MAGIC notebook usage on the `serverless_gpu` schema carries `notebook_id`.
-- MAGIC
-- MAGIC `v_nb_reserved_sessions`: each N1 row with its hold's match, from the on-demand GPU rows of any of the hold's
-- MAGIC notebooks that overlap it (hold start to `idle_end`). `nb_match`, the same for every row of a hold:
-- MAGIC - 'on-demand GPU': billed per notebook, so not the reservation (another accelerator, or bursting).
-- MAGIC - 'recent': no rows, but the hold ended in the last 24 hours and billing may not have landed yet.
-- MAGIC - 'reserved': no rows. Only these flow on.
-- MAGIC
-- MAGIC `gpus` = `nb_gpus x share`, so summing `hold_s x gpus` over a hold's rows gives the hold's GPU-seconds once.
-- MAGIC
-- MAGIC Elimination breaks if on-demand GPU notebook usage bills without `notebook_id` (the older `ai_runtime` schema):
-- MAGIC those holds would read as reserved. N2a's `od_rows_no_workload_key` must be 0 for the workspace.

-- COMMAND ----------

-- DBTITLE 1,N2 · v_nb_gpu_billing
CREATE OR REPLACE TABLE v_nb_gpu_billing AS
SELECT
  u.workspace_id,
  u.usage_metadata.notebook_id                    AS notebook_id,
  u.usage_metadata.job_id                         AS job_id,
  u.usage_metadata.ai_runtime_workload_id         AS workload_id,
  u.usage_start_time,
  u.usage_end_time,
  u.usage_quantity,
  u.product_features.ai_runtime.compute_type      AS compute_type,
  u.product_features.serverless_gpu.workload_type AS sgc_workload_type
FROM system.billing.usage u
WHERE u.usage_date >= DATE '2026-07-27'  -- since minus 7 days (literal)
  AND (u.product_features.ai_runtime IS NOT NULL OR u.product_features.serverless_gpu IS NOT NULL)
  AND COALESCE(u.product_features.ai_runtime.compute_type, '') <> 'RESERVED_COMPUTE'

-- COMMAND ----------

-- DBTITLE 1,N2 · v_nb_reserved_sessions
CREATE OR REPLACE TABLE v_nb_reserved_sessions AS
WITH od AS (
  SELECT h.workspace_id, h.session_id, h.island,
         COUNT(b.usage_quantity) AS od_rows,
         SUM(b.usage_quantity)   AS od_dbus
  FROM (SELECT DISTINCT workspace_id, session_id, island, notebook_id, hold_start, idle_end FROM v_nb_sessions) h
  LEFT JOIN v_nb_gpu_billing b
    ON b.workspace_id      = h.workspace_id
   AND b.notebook_id       = h.notebook_id
   AND b.usage_end_time    > h.hold_start
   AND b.usage_start_time  < h.idle_end
  GROUP BY 1, 2, 3
)
SELECT
  s.*,
  od.od_rows,
  od.od_dbus,
  CASE WHEN od.od_rows > 0                                      THEN 'on-demand GPU'
       WHEN s.idle_end > current_timestamp() - INTERVAL 24 HOURS THEN 'recent'
       ELSE                                                          'reserved' END AS nb_match,
  p.nb_gpus * s.share                                                               AS gpus,
  TIMESTAMPDIFF(SECOND, s.hold_start, s.activity_end)                               AS activity_s,
  TIMESTAMPDIFF(SECOND, s.hold_start, s.idle_end)                                   AS idle_timeout_s,
  TIMESTAMPDIFF(SECOND, s.hold_start, s.hold_end)                                   AS hold_s
FROM v_nb_sessions s
JOIN od USING (workspace_id, session_id, island)
CROSS JOIN v_params p

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N2a. Holds by match
-- MAGIC `sessions` = distinct session IDs, `holds` = holds across them. `holds_with_commands` = 0 everywhere means
-- MAGIC verbose audit is off (see N1a). Hold hours are per hold (not per notebook). `od_rows_no_workload_key` counts the
-- MAGIC workspace's on-demand GPU rows in the window with no notebook, job or workload ID: if it's above 0, some
-- MAGIC on-demand notebook usage can't be seen, and 'reserved' may include on-demand holds.

-- COMMAND ----------

-- DBTITLE 1,N2a. Holds by match
WITH h AS (
  SELECT workspace_id, nb_match, session_id, island,
         MAX(hold_commands)                                AS commands,
         MAX(IF(ended_by_attach_at IS NOT NULL, 1, 0))     AS ended_by_attach,
         MAX(idle_timeout_s)                               AS idle_timeout_s,
         SUM(activity_s * gpus)                            AS activity_gpu_s,
         SUM(idle_timeout_s * gpus)                        AS idle_timeout_gpu_s
  FROM v_nb_reserved_sessions
  GROUP BY ALL
),
who AS (
  SELECT workspace_id, nb_match, COUNT(DISTINCT notebook_id) AS notebooks, COUNT(DISTINCT actor) AS users
  FROM v_nb_reserved_sessions
  GROUP BY 1, 2
),
k AS (
  SELECT b.workspace_id, COUNT(*) AS od_rows_no_workload_key
  FROM v_nb_gpu_billing b
  CROSS JOIN v_params p
  WHERE b.notebook_id IS NULL AND b.job_id IS NULL AND b.workload_id IS NULL
    AND b.usage_start_time >= p.since AND b.usage_start_time < p.until
  GROUP BY 1
)
SELECT h.workspace_id, h.nb_match, w.notebooks, w.users,
       COUNT(DISTINCT h.session_id)                          AS sessions,
       COUNT(*)                                              AS holds,
       SUM(IF(h.commands > 0, 1, 0))                         AS holds_with_commands,
       SUM(h.ended_by_attach)                                AS holds_ended_by_attach,
       ROUND(SUM(h.activity_gpu_s) / 3600.0, 1)              AS activity_gpu_hours,
       ROUND(SUM(h.idle_timeout_gpu_s) / 3600.0, 1)          AS idle_timeout_gpu_hours,
       ROUND(percentile(h.idle_timeout_s, 0.5) / 3600.0, 2)  AS p50_hold_hours,
       ROUND(percentile(h.idle_timeout_s, 0.95) / 3600.0, 2) AS p95_hold_hours,
       ROUND(MAX(h.idle_timeout_s) / 3600.0, 2)              AS max_hold_hours,
       COALESCE(MAX(k.od_rows_no_workload_key), 0)           AS od_rows_no_workload_key
FROM h
JOIN who w USING (workspace_id, nb_match)
LEFT JOIN k USING (workspace_id)
GROUP BY h.workspace_id, h.nb_match, w.notebooks, w.users
ORDER BY h.workspace_id, holds DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N2a chart. Notebook GPU-hours by match
-- MAGIC One bar for each match. `▓` is the time from the first event of a hold to its last event. `▄` is the idle
-- MAGIC timeout after the last event. The longest bar is 40 characters. Only the 'reserved' holds go on to N3.

-- COMMAND ----------

-- DBTITLE 1,N2a chart. Notebook GPU-hours by match
WITH m AS (
  SELECT nb_match,
         COUNT(DISTINCT session_id, island)         AS holds,
         SUM(activity_s * gpus) / 3600.0            AS event_gpu_hours,    -- from the first event of a hold to its last
         SUM((hold_s - activity_s) * gpus) / 3600.0 AS timeout_gpu_hours   -- the idle timeout after the last event
  FROM v_nb_reserved_sessions
  GROUP BY 1
),
s AS (
  -- the longest bar is 40 characters
  SELECT NULLIF(MAX(event_gpu_hours + timeout_gpu_hours), 0) / 40.0 AS per_char FROM m
)
SELECT IF(m.nb_match = 'reserved', 'reserved (goes on to N3)', concat(m.nb_match, ' (left out)')) AS nb_match,
       m.holds,
       ROUND(m.event_gpu_hours + m.timeout_gpu_hours, 1)                                     AS gpu_hours,
       ROUND(m.event_gpu_hours, 1)                                                           AS event_gpu_hours,
       ROUND(m.timeout_gpu_hours, 1)                                                         AS idle_timeout_gpu_hours,
       ROUND(100 * m.timeout_gpu_hours / NULLIF(m.event_gpu_hours + m.timeout_gpu_hours, 0)) AS idle_timeout_percent,
       concat(repeat('▓', CAST(ROUND(m.event_gpu_hours / s.per_char) AS INT)),
              repeat('▄', CAST(ROUND((m.event_gpu_hours + m.timeout_gpu_hours) / s.per_char) AS INT)
                          - CAST(ROUND(m.event_gpu_hours / s.per_char) AS INT)))             AS `GPU-hours`
FROM m
CROSS JOIN s
ORDER BY m.event_gpu_hours + m.timeout_gpu_hours DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N2b. Holds shared across notebooks or users
-- MAGIC Holds with more than one (notebook, user). These are split by `share`, not double counted, so `gpu_hours` is
-- MAGIC the hold's total once. Informational: shows how common shared sessions are.

-- COMMAND ----------

-- DBTITLE 1,N2b. Holds shared across notebooks or users
SELECT session_id, island,
       COUNT(*)                              AS rows,
       COUNT(DISTINCT notebook_id)           AS notebooks,
       COUNT(DISTINCT actor)                 AS users,
       any_value(nb_match)                   AS nb_match,
       MIN(hold_start)                       AS hold_start,
       ROUND(MAX(idle_timeout_s) / 3600.0, 2) AS hold_hours,
       ROUND(SUM(hold_s * gpus) / 3600.0, 1) AS gpu_hours
FROM v_nb_reserved_sessions
GROUP BY 1, 2
HAVING COUNT(*) > 1
ORDER BY gpu_hours DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N2c. Peak GPUs held by reserved notebook holds
-- MAGIC Running total of `gpus` from hold start to `hold_end` over the 'reserved' rows, per workspace: the busiest days
-- MAGIC first. Notebooks alone can't hold more than `reserved_gpus`, so `peak_nb_gpus` above it means N1/N2 still
-- MAGIC overcount. Jobs share the same GPUs, so a peak below the cap doesn't prove the hold is right.

-- COMMAND ----------

-- DBTITLE 1,N2c. Peak GPUs held by reserved notebook holds
WITH ev AS (
  SELECT workspace_id, hold_start AS t, gpus AS d FROM v_nb_reserved_sessions WHERE nb_match = 'reserved'
  UNION ALL
  SELECT workspace_id, hold_end, -gpus FROM v_nb_reserved_sessions WHERE nb_match = 'reserved'
),
run AS (
  -- releases (negative d) sort before acquisitions at the same instant
  SELECT workspace_id, t,
         SUM(d) OVER (PARTITION BY workspace_id ORDER BY t, d ROWS UNBOUNDED PRECEDING) AS gpus_held
  FROM ev
)
SELECT r.workspace_id,
       to_date(r.t)                            AS day,
       ROUND(MAX(r.gpus_held), 1)              AS peak_nb_gpus,
       max_by(r.t, r.gpus_held)                AS peak_at,
       MAX(p.reserved_gpus)                    AS reserved_gpus,
       MAX(r.gpus_held) > MAX(p.reserved_gpus) AS over_cap
FROM run r
CROSS JOIN v_params p
GROUP BY 1, 2
ORDER BY peak_nb_gpus DESC
LIMIT 30

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N2d. Reserved notebook GPU-hours by assumed longest cell
-- MAGIC Without command durations, a gap between commands is either idle (GPUs released after the idle timeout) or a cell
-- MAGIC still running. This rebuilds the holds of the sessions N2 found 'reserved', treating any gap up to `gap_min`
-- MAGIC as one hold (a running cell), then adds the idle timeout after the last activity. `gap_min` = 60 is N1's
-- MAGIC answer; the never-split row is attach to last activity, about the old model. Per session (one node), so shared
-- MAGIC sessions count once; holds aren't cut at an attach elsewhere here.
-- MAGIC
-- MAGIC Read it with the cap: `days_over_cap` > 0 means notebooks alone held more than `reserved_gpus` at some point,
-- MAGIC so that assumption is too generous. The largest `gap_min` with no days over the cap bounds the notebook total.

-- COMMAND ----------

-- DBTITLE 1,N2d. Reserved notebook GPU-hours by assumed longest cell
WITH g AS (
  SELECT explode(array(60, 120, 240, 480, 1440, 525600)) AS gap_min
),
res AS (
  SELECT workspace_id, session_id
  FROM v_nb_reserved_sessions
  GROUP BY 1, 2
  HAVING MIN(nb_match) = 'reserved' AND MAX(nb_match) = 'reserved'
),
ev AS (
  SELECT e.workspace_id, e.compute_id AS session_id,
         IF(e.action_name = 'runCommand',
            timestamp_millis(unix_millis(e.event_time) - CAST(COALESCE(e.exec_s, 0) * 1000 AS BIGINT)),
            e.event_time)          AS start_t,
         e.event_time              AS end_t,
         p.until,
         p.nb_idle_timeout_min     AS idle_min
  FROM v_nb_audit e
  JOIN res r ON r.workspace_id = e.workspace_id AND r.session_id = e.compute_id
  CROSS JOIN v_params p
  WHERE e.notebook_id IS NOT NULL
    AND ((e.action_name = 'attachNotebook' AND e.ok) OR e.action_name IN ('submitCommand', 'runCommand'))
    AND e.event_time < p.until
),
ordered AS (
  SELECT g.gap_min, ev.*,
         MAX(ev.end_t) OVER (PARTITION BY g.gap_min, ev.workspace_id, ev.session_id ORDER BY ev.start_t, ev.end_t
                             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_end
  FROM ev
  CROSS JOIN g
),
numbered AS (
  SELECT o.*,
         SUM(IF(o.prev_end IS NULL OR o.start_t > timestampadd(MINUTE, o.gap_min, o.prev_end), 1, 0))
           OVER (PARTITION BY o.gap_min, o.workspace_id, o.session_id ORDER BY o.start_t, o.end_t
                 ROWS UNBOUNDED PRECEDING) AS island
  FROM ordered o
),
holds AS (
  SELECT gap_min, workspace_id, session_id, island,
         MIN(start_t)                                                       AS hold_start,
         LEAST(MAX(until), timestampadd(MINUTE, MAX(idle_min), MAX(end_t))) AS hold_end
  FROM numbered
  GROUP BY 1, 2, 3, 4
),
deltas AS (
  SELECT gap_min, workspace_id, hold_start AS t, 1 AS d FROM holds
  UNION ALL
  SELECT gap_min, workspace_id, hold_end, -1 FROM holds
),
run AS (
  SELECT gap_min, workspace_id, t,
         SUM(d) OVER (PARTITION BY gap_min, workspace_id ORDER BY t, d ROWS UNBOUNDED PRECEDING) AS nodes_held
  FROM deltas
),
peak AS (
  SELECT r.gap_min, r.workspace_id,
         MAX(r.nodes_held) * MAX(p.nb_gpus)                                                    AS peak_gpus,
         COUNT(DISTINCT IF(r.nodes_held * p.nb_gpus > p.reserved_gpus, to_date(r.t), NULL))    AS days_over_cap
  FROM run r
  CROSS JOIN v_params p
  GROUP BY 1, 2
)
SELECT h.workspace_id,
       IF(h.gap_min = 525600, 'never split', CAST(h.gap_min AS STRING))                      AS gap_min,
       COUNT(*)                                                                               AS holds,
       ROUND(SUM(TIMESTAMPDIFF(SECOND, h.hold_start, h.hold_end)) * MAX(p.nb_gpus) / 3600.0, 1) AS gpu_hours,
       MAX(k.peak_gpus)                                                                       AS peak_gpus,
       MAX(k.days_over_cap)                                                                   AS days_over_cap,
       MAX(p.reserved_gpus)                                                                   AS reserved_gpus
FROM holds h
JOIN peak k USING (gap_min, workspace_id)
CROSS JOIN v_params p
GROUP BY h.workspace_id, h.gap_min
ORDER BY h.workspace_id, h.gap_min

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N2d chart. One session under six gap settings
-- MAGIC ![Example: one session under the six settings of the longest gap](./figures/n2d_gap_settings.png)
-- MAGIC
-- MAGIC The figure shows example data for one session. The cell below draws one day of one session from the tables of
-- MAGIC this workspace. It shows what the rows of N2d mean. It picks the session and the day with the most gaps of 1
-- MAGIC to 8 hours between events. To draw a session of your choice, put its ID in `cfg` at the top of the cell.
-- MAGIC
-- MAGIC How to read the result. One character is 30 minutes.
-- MAGIC - The line 'events' has `▀` for each half hour with one or more events.
-- MAGIC - Each line below it makes holds from the same events, with a different setting for the longest gap that does
-- MAGIC   not end a hold. `▓` is a hold from its first event to its last event. `▄` is the idle timeout after it.
-- MAGIC - '60 min (N1)' is the setting of N1. A longer setting joins holds across the gaps, so the session counts more
-- MAGIC   GPU-hours.
-- MAGIC - `holds` and `gpu_hours` are for the events of this day only. The table above has the totals for all
-- MAGIC   sessions.
-- MAGIC
-- MAGIC This chart does not cut a hold at an attach to other compute, the same as N2d.

-- COMMAND ----------

-- DBTITLE 1,N2d chart. One session under six gap settings
WITH cfg AS (
  SELECT CAST(NULL AS STRING) AS session_id   -- to draw one session, put its ID here in place of NULL
),
res AS (
  -- the sessions that N2 found 'reserved', as N2d reads them
  SELECT workspace_id, session_id
  FROM v_nb_reserved_sessions
  GROUP BY 1, 2
  HAVING MIN(nb_match) = 'reserved' AND MAX(nb_match) = 'reserved'
),
ev AS (
  SELECT e.workspace_id, e.compute_id AS session_id,
         IF(e.action_name = 'runCommand',
            timestamp_millis(unix_millis(e.event_time) - CAST(COALESCE(e.exec_s, 0) * 1000 AS BIGINT)),
            e.event_time) AS start_t,
         e.event_time     AS end_t
  FROM v_nb_audit e
  JOIN res r ON r.workspace_id = e.workspace_id AND r.session_id = e.compute_id
  CROSS JOIN v_params p
  WHERE e.notebook_id IS NOT NULL
    AND ((e.action_name = 'attachNotebook' AND e.ok) OR e.action_name IN ('submitCommand', 'runCommand'))
    AND e.event_time < p.until
),
gaps AS (
  SELECT ev.*, LAG(end_t) OVER (PARTITION BY workspace_id, session_id ORDER BY start_t, end_t) AS prev_t
  FROM ev
),
pick AS (
  -- one session and one day: the day with the most gaps of 1 to 8 hours between its events
  SELECT g.workspace_id, g.session_id, to_date(g.start_t) AS day
  FROM gaps g
  CROSS JOIN cfg c
  WHERE c.session_id IS NULL OR g.session_id = c.session_id
  GROUP BY 1, 2, 3
  ORDER BY SUM(IF(to_date(g.prev_t) = to_date(g.start_t)
                  AND TIMESTAMPDIFF(MINUTE, g.prev_t, g.start_t) BETWEEN 61 AND 480, 1, 0)) DESC,
           COUNT(*) DESC, g.session_id, day
  LIMIT 1
),
e1 AS (
  -- the events of that session on that day
  SELECT ev.start_t, ev.end_t
  FROM ev
  JOIN pick k ON k.workspace_id = ev.workspace_id AND k.session_id = ev.session_id AND to_date(ev.start_t) = k.day
),
g AS (
  SELECT explode(array(60, 120, 240, 480, 1440, 525600)) AS gap_min   -- the settings of N2d
),
ordered AS (
  SELECT g.gap_min, e1.start_t, e1.end_t,
         MAX(e1.end_t) OVER (PARTITION BY g.gap_min ORDER BY e1.start_t, e1.end_t
                             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_end
  FROM e1
  CROSS JOIN g
),
numbered AS (
  -- a new hold starts when the event begins more than gap_min after everything before it ended
  SELECT o.*,
         SUM(IF(o.prev_end IS NULL OR o.start_t > timestampadd(MINUTE, o.gap_min, o.prev_end), 1, 0))
           OVER (PARTITION BY o.gap_min ORDER BY o.start_t, o.end_t ROWS UNBOUNDED PRECEDING) AS island
  FROM ordered o
),
holds AS (
  SELECT n.gap_min, n.island,
         MIN(n.start_t)                                                                       AS first_event,
         MAX(n.end_t)                                                                         AS last_event,
         LEAST(MAX(p.until), timestampadd(MINUTE, MAX(p.nb_idle_timeout_min), MAX(n.end_t))) AS hold_end
  FROM numbered n
  CROSS JOIN v_params p
  GROUP BY 1, 2
),
slots AS (
  -- the 48 half hours of the day
  SELECT x.i,
         timestampadd(MINUTE, 30 * x.i, CAST(k.day AS TIMESTAMP))       AS slot_start,
         timestampadd(MINUTE, 30 * (x.i + 1), CAST(k.day AS TIMESTAMP)) AS slot_end
  FROM pick k
  CROSS JOIN (SELECT explode(sequence(0, 47)) AS i) x
),
cells AS (
  -- line 0 has the events: ▀ is a half hour with one or more events
  SELECT 0 AS gap_min, s.i, IF(COUNT(e.end_t) > 0, '▀', '░') AS c
  FROM slots s
  LEFT JOIN e1 e ON e.end_t >= s.slot_start AND e.end_t < s.slot_end
  GROUP BY 1, 2
  UNION ALL
  -- one line for each setting: ▓ from the first event of a hold to its last event, ▄ the idle timeout after it
  SELECT g.gap_min, s.i,
         CASE WHEN COUNT(IF(h.last_event >= s.slot_start, 1, NULL)) > 0 THEN '▓'
              WHEN COUNT(h.island) > 0                                   THEN '▄'
              ELSE '░' END
  FROM g
  CROSS JOIN slots s
  LEFT JOIN holds h ON h.gap_min = g.gap_min AND h.first_event < s.slot_end AND h.hold_end > s.slot_start
  GROUP BY 1, 2
),
drawn AS (
  SELECT gap_min, array_join(transform(array_sort(collect_list(struct(i, c))), x -> x.c), '') AS t
  FROM cells
  GROUP BY 1
),
totals AS (
  SELECT h.gap_min, COUNT(*) AS holds,
         ROUND(SUM(TIMESTAMPDIFF(SECOND, h.first_event, h.hold_end)) * MAX(p.nb_gpus) / 3600.0, 1) AS gpu_hours
  FROM holds h
  CROSS JOIN v_params p
  GROUP BY 1
)
SELECT k.session_id, k.day,
       CASE w.gap_min WHEN 0      THEN 'events'
                      WHEN 525600 THEN 'never split'
                      ELSE concat(w.gap_min, ' min', IF(w.gap_min = p.nb_idle_timeout_min, ' (N1)', ''))
       END                 AS longest_gap,
       t.holds, t.gpu_hours,
       substr(w.t, 1, 12)  AS `00:00 to 06:00`,
       substr(w.t, 13, 12) AS `06:00 to 12:00`,
       substr(w.t, 25, 12) AS `12:00 to 18:00`,
       substr(w.t, 37, 12) AS `18:00 to 24:00`
FROM drawn w
CROSS JOIN pick k
CROSS JOIN v_params p
LEFT JOIN totals t ON t.gap_min = w.gap_min
ORDER BY w.gap_min

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N2e. Long gaps: re-attached or not?
-- MAGIC Per the scheduler code (not verified hands-on), the idle clock runs from command *completion*, so a running
-- MAGIC cell keeps the session alive. After 60 idle minutes the session is terminated and its GPUs released, so running
-- MAGIC another cell needs a new attach. That attach can return the same session ID: the attach key is notebook, policy and
-- MAGIC accelerator, and it is kept for weeks. So for each gap between activity on a 'reserved' session, look at what
-- MAGIC came next:
-- MAGIC - `attachNotebook`: the session had ended and was re-attached. Splitting the hold here (N1) is right.
-- MAGIC - `submitCommand` with no attach before it: the session was still alive, which over a gap longer than the
-- MAGIC   timeout means a cell was running. N1 undercounts these by `extra_gpu_hours_if_running`.
-- MAGIC
-- MAGIC That the webapp logs an attach before a cell submitted to an ended session is an inference from the code, not
-- MAGIC verified. Sample a few of the long-gap sessions to confirm.

-- COMMAND ----------

-- DBTITLE 1,N2e. Long gaps: re-attached or not?
WITH res AS (
  SELECT workspace_id, session_id
  FROM v_nb_reserved_sessions
  GROUP BY 1, 2
  HAVING MIN(nb_match) = 'reserved' AND MAX(nb_match) = 'reserved'
),
ev AS (
  SELECT e.workspace_id, e.compute_id AS session_id, e.action_name, e.event_time
  FROM v_nb_audit e
  JOIN res r ON r.workspace_id = e.workspace_id AND r.session_id = e.compute_id
  CROSS JOIN v_params p
  WHERE e.notebook_id IS NOT NULL
    AND ((e.action_name = 'attachNotebook' AND e.ok) OR e.action_name IN ('submitCommand', 'runCommand'))
    AND e.event_time < p.until
),
seq AS (
  -- attach sorts before submit at the same instant
  SELECT ev.*,
         LAG(event_time) OVER (PARTITION BY workspace_id, session_id ORDER BY event_time, action_name) AS prev_t
  FROM ev
),
gaps AS (
  SELECT s.*, TIMESTAMPDIFF(SECOND, s.prev_t, s.event_time) / 60.0 AS gap_min
  FROM seq s
  WHERE s.prev_t IS NOT NULL
)
SELECT CASE WHEN g.gap_min <= p.nb_idle_timeout_min THEN '1. within timeout'
            WHEN g.gap_min <= 240                   THEN '2. timeout to 4 h'
            WHEN g.gap_min <= 1440                  THEN '3. 4 to 24 h'
            ELSE                                         '4. over 24 h' END                 AS gap_bucket,
       g.action_name                                                                        AS next_event,
       COUNT(*)                                                                             AS gaps,
       COUNT(DISTINCT g.session_id)                                                         AS sessions,
       ROUND(SUM(GREATEST(g.gap_min - p.nb_idle_timeout_min, 0)) / 60.0 * MAX(p.nb_gpus), 1) AS extra_gpu_hours_if_running
FROM gaps g
CROSS JOIN v_params p
GROUP BY ALL
ORDER BY gap_bucket, next_event

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## N3. Policy per reserved hold
-- MAGIC `v_nb_policy_rows`: every billing row of those notebooks that carries a usage policy (any product), back to
-- MAGIC `since` minus 90 days (literal). `principal` is the row's identity (AIR rows carry only created_by).
-- MAGIC
-- MAGIC `v_nb_session_policy`: each 'reserved' row (hold, notebook, user) takes one billing row's policy: the same
-- MAGIC user's rows first, then the latest row at or before the hold start, else the earliest after. `policy_source` says which. NULL policy = the notebook
-- MAGIC has no policy-bearing billing in the lookback: look the notebook up in the Environment panel instead.

-- COMMAND ----------

-- DBTITLE 1,N3 · v_nb_policy_rows
CREATE OR REPLACE TABLE v_nb_policy_rows AS
SELECT
  u.workspace_id,
  u.usage_metadata.notebook_id     AS notebook_id,
  u.usage_metadata.usage_policy_id AS policy_id,
  COALESCE(u.identity_metadata.run_as, u.identity_metadata.owned_by, u.identity_metadata.created_by) AS principal,
  u.usage_start_time,
  u.billing_origin_product
FROM system.billing.usage u
WHERE u.usage_date >= DATE '2026-05-05'  -- since minus 90 days (literal)
  AND u.usage_metadata.usage_policy_id IS NOT NULL
  AND u.usage_metadata.notebook_id IN (SELECT DISTINCT notebook_id FROM v_nb_reserved_sessions WHERE nb_match = 'reserved')

-- COMMAND ----------

-- DBTITLE 1,N3 · v_nb_session_policy
CREATE OR REPLACE TABLE v_nb_session_policy AS
SELECT
  s.*,
  r.policy_id,
  r.usage_start_time       AS policy_row_time,
  r.billing_origin_product AS policy_row_product,
  CASE WHEN r.policy_id IS NOT NULL THEN
    concat(IF(r.principal = s.actor, 'same user', 'other user'), ', ',
           IF(r.usage_start_time <= s.hold_start, 'before', 'after'), ' start') END AS policy_source
FROM v_nb_reserved_sessions s
LEFT JOIN v_nb_policy_rows r
  ON r.workspace_id = s.workspace_id
 AND r.notebook_id  = s.notebook_id
WHERE s.nb_match = 'reserved'
QUALIFY ROW_NUMBER() OVER (
  PARTITION BY s.workspace_id, s.session_id, s.island, s.notebook_id, s.actor
  ORDER BY (r.principal = s.actor) DESC NULLS LAST,
           IF(r.usage_start_time <= s.hold_start, r.usage_start_time, NULL) DESC NULLS LAST,
           r.usage_start_time) = 1

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N3a. Reserved notebook GPU-hours by policy source
-- MAGIC A reserved hold has no policy of its own. N3 takes the policy from one billing line of the same notebook
-- MAGIC that carries a policy. This cell shows where the policy of each hold came from.
-- MAGIC
-- MAGIC `policy_source` describes that billing line:
-- MAGIC - 'same user' or 'other user': the line was billed to the person who held the GPUs, or to a different person.
-- MAGIC - 'before start' or 'after start': the usage on the line began at or before the hold started, or after it.
-- MAGIC   The hold starts at its first attach or command (`hold_start`).
-- MAGIC
-- MAGIC 'same user, before start' is the strongest source. It is the latest policy that this person was billed under
-- MAGIC on this notebook before the hold began.
-- MAGIC
-- MAGIC A NULL `policy_source` means that the notebook has no billing line with a policy, on any product. N3 cannot
-- MAGIC give these holds a policy. N3d shows why they have none. N4 then takes the policy from the user's use cases,
-- MAGIC and N4b shows the result.
-- MAGIC
-- MAGIC `policy_row_product` is the product of that billing line. `holds` counts (hold, notebook, user) rows.

-- COMMAND ----------

-- DBTITLE 1,N3a. Reserved notebook GPU-hours by policy source
SELECT policy_source, policy_row_product,
       COUNT(DISTINCT notebook_id)           AS notebooks,
       COUNT(*)                              AS holds,
       ROUND(SUM(hold_s * gpus) / 3600.0, 1) AS gpu_hours
FROM v_nb_session_policy
GROUP BY ALL
ORDER BY gpu_hours DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N3a chart. Where the policy of a hold comes from
-- MAGIC One bar for each source of the policy, in reserved notebook GPU-hours. The longest bar is 40 characters. `▓`
-- MAGIC hours have a policy. The `▒` bar has the holds with no policy after N3. N4 works on those holds.

-- COMMAND ----------

-- DBTITLE 1,N3a chart. Where the policy of a hold comes from
WITH s AS (
  SELECT policy_source, COUNT(DISTINCT notebook_id) AS notebooks, SUM(hold_s * gpus) / 3600.0 AS gpu_hours
  FROM v_nb_session_policy
  GROUP BY 1
),
t AS (
  -- the longest bar is 40 characters
  SELECT NULLIF(MAX(gpu_hours), 0) / 40.0 AS per_char, NULLIF(SUM(gpu_hours), 0) AS total FROM s
)
SELECT COALESCE(s.policy_source, '(no billing line with a policy)')                             AS policy_source,
       s.notebooks,
       ROUND(s.gpu_hours, 1)                                                                    AS gpu_hours,
       ROUND(100 * s.gpu_hours / t.total, 1)                                                    AS percent,
       repeat(IF(s.policy_source IS NULL, '▒', '▓'), CAST(ROUND(s.gpu_hours / t.per_char) AS INT)) AS `GPU-hours`
FROM s
CROSS JOIN t
ORDER BY s.policy_source IS NULL, s.gpu_hours DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N3b. Holds with a policy change around the start
-- MAGIC Holds whose notebook billed under a different policy before and after the hold start (same user). The
-- MAGIC policy may have been changed when the user switched to GPU, so N3 can pick the wrong one for these.

-- COMMAND ----------

-- DBTITLE 1,N3b. Holds with a policy change around the start
WITH x AS (
  SELECT s.session_id, s.island, s.notebook_id, s.path, s.actor, s.hold_start, s.hold_s, s.gpus, s.policy_id,
         max_by(r.policy_id, IF(r.usage_start_time <= s.hold_start, r.usage_start_time, NULL)) AS policy_before,
         min_by(r.policy_id, IF(r.usage_start_time >  s.hold_start, r.usage_start_time, NULL)) AS policy_after
  FROM v_nb_session_policy s
  JOIN v_nb_policy_rows r
    ON r.workspace_id = s.workspace_id AND r.notebook_id = s.notebook_id AND r.principal = s.actor
  GROUP BY ALL
)
SELECT notebook_id, path, actor, hold_start, policy_id AS chosen_policy, policy_before, policy_after,
       ROUND(hold_s * gpus / 3600.0, 1) AS gpu_hours
FROM x
WHERE policy_before <> policy_after
ORDER BY gpu_hours DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N3c. Who ran it: reserved notebook GPU-hours per user and policy
-- MAGIC `actor` = the attaching user.

-- COMMAND ----------

-- DBTITLE 1,N3c. Who ran it: reserved notebook GPU-hours per user and policy
SELECT actor, policy_id,
       COUNT(DISTINCT notebook_id)           AS notebooks,
       COUNT(*)                              AS holds,
       ROUND(SUM(hold_s * gpus) / 3600.0, 1) AS gpu_hours
FROM v_nb_session_policy
GROUP BY ALL
ORDER BY gpu_hours DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N3d. Reserved holds with no policy: why
-- MAGIC For notebooks whose holds got a NULL policy in N3, all their billing rows of any product in the N3 lookback.
-- MAGIC - 'billed, never with a policy': the notebook ran without an explicit policy. NULL may be the right answer
-- MAGIC   (check whether the workspace uses a default policy).
-- MAGIC - 'no billing rows at all': no evidence either way, typically a notebook that only ever ran on the reservation.
-- MAGIC   N3e shows whether the user's policy could fill these.
-- MAGIC Reads `system.billing.usage`; the date literal matches N3's (`since` minus 90 days).

-- COMMAND ----------

-- DBTITLE 1,N3d. Reserved holds with no policy: why
WITH nulls AS (
  SELECT workspace_id, notebook_id, COUNT(*) AS holds, SUM(hold_s * gpus) / 3600.0 AS gpu_hours
  FROM v_nb_session_policy
  WHERE policy_id IS NULL
  GROUP BY 1, 2
),
billed AS (
  SELECT u.workspace_id, u.usage_metadata.notebook_id AS notebook_id,
         COUNT(*)                              AS billing_rows,
         collect_set(u.billing_origin_product) AS products
  FROM system.billing.usage u
  WHERE u.usage_date >= DATE '2026-05-05'  -- since minus 90 days (literal, as in N3)
    AND u.usage_metadata.notebook_id IN (SELECT notebook_id FROM nulls)
  GROUP BY 1, 2
)
SELECT IF(b.notebook_id IS NULL, 'no billing rows at all', 'billed, never with a policy') AS bucket,
       COUNT(*)                                         AS notebooks,
       SUM(n.holds)                                     AS holds,
       ROUND(SUM(n.gpu_hours), 1)                       AS gpu_hours,
       SUM(b.billing_rows)                              AS billing_rows,
       array_distinct(flatten(collect_list(b.products))) AS products
FROM nulls n
LEFT JOIN billed b USING (workspace_id, notebook_id)
GROUP BY 1

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N3e. Could the user's policy fill the NULLs?
-- MAGIC For each user with NULL-policy holds, the policies on their own billing rows (any product, N3 lookback),
-- MAGIC bucketed by how many policies they have. If most `null_gpu_hours` belong to users with exactly one policy, that
-- MAGIC policy is a reasonable fallback, labeled as such. `avg_top_share` = share of the user's policy DBUs on their
-- MAGIC most-used policy. Counts only, no names.

-- COMMAND ----------

-- DBTITLE 1,N3e. Could the user's policy fill the NULLs?
WITH nu AS (
  SELECT actor, SUM(hold_s * gpus) / 3600.0 AS gpu_hours
  FROM v_nb_session_policy
  WHERE policy_id IS NULL
  GROUP BY 1
),
up AS (
  SELECT COALESCE(u.identity_metadata.run_as, u.identity_metadata.owned_by, u.identity_metadata.created_by) AS actor,
         u.usage_metadata.usage_policy_id AS policy_id,
         SUM(u.usage_quantity)            AS dbus
  FROM system.billing.usage u
  WHERE u.usage_date >= DATE '2026-05-05'  -- since minus 90 days (literal, as in N3)
    AND u.usage_metadata.usage_policy_id IS NOT NULL
    AND COALESCE(u.identity_metadata.run_as, u.identity_metadata.owned_by, u.identity_metadata.created_by)
        IN (SELECT actor FROM nu)
  GROUP BY 1, 2
),
per_user AS (
  SELECT nu.actor,
         MAX(nu.gpu_hours)             AS gpu_hours,
         COUNT(up.policy_id)           AS policies,
         MAX(up.dbus) / SUM(up.dbus)   AS top_share
  FROM nu
  LEFT JOIN up ON up.actor = nu.actor
  GROUP BY 1
)
SELECT CASE WHEN policies = 0 THEN '0' WHEN policies = 1 THEN '1' ELSE '2+' END AS user_policies,
       COUNT(*)                   AS users,
       ROUND(SUM(gpu_hours), 1)   AS null_gpu_hours,
       ROUND(AVG(top_share), 2)   AS avg_top_share
FROM per_user
GROUP BY 1
ORDER BY 1

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## N4. Policy from each user's use cases
-- MAGIC Notebook policy selection, per the serverless usage policy docs: a user with one permitted policy gets it
-- MAGIC automatically; a user with several picks one, and "if a user doesn't select a policy, the setting defaults to
-- MAGIC whichever policy comes first alphabetically". Per the attach code, a notebook's stored policy is checked against
-- MAGIC the user's permissions at attach and re-resolved if it isn't permitted.
-- MAGIC
-- MAGIC The permitted policies come from a **use-case sheet** (input): one row per use case, `use_case_name` plus
-- MAGIC `team_member_standard_identifier_list` (ARRAY<STRING>: the members' user IDs, as they appear in `actor`). A use case is tied to
-- MAGIC its policy by a custom tag on the policy, so N4 finds each use case's policy from the tags on that policy's
-- MAGIC billed usage, then treats a user's use cases' policies as their permitted policies.
-- MAGIC
-- MAGIC Load the sheet: save it as CSV, upload it to a volume (or create a table from it in Catalog Explorer), and fill
-- MAGIC in the `N4 · v_use_case_members_raw` cell. If it's left empty, every hold is 'user not in list' and N4 keeps N3's
-- MAGIC answer, so downstream results don't change.

-- COMMAND ----------

-- DBTITLE 1,N4 · v_use_case_members_raw (input)
-- Load the use-case sheet, replacing the table. team_member_standard_identifier_list is ARRAY<STRING>. From a table
-- that already has the array column:
--   CREATE OR REPLACE TABLE v_use_case_members_raw AS
--   SELECT use_case_name, team_member_standard_identifier_list FROM <uploaded table>;
-- From a CSV in a volume, where the list arrives as text, convert it: from_json for a JSON array ("["a","b"]"),
-- split for a delimited list ("a, b"):
--   CREATE OR REPLACE TABLE v_use_case_members_raw AS
--   SELECT use_case_name,
--          split(team_member_standard_identifier_list, '[,;\\s]+') AS team_member_standard_identifier_list
--   FROM read_files('/Volumes/<catalog>/<schema>/<volume>/use_cases.csv', format => 'csv', header => true);
-- This cell only creates an empty table if none exists, so it never overwrites a loaded sheet. An existing table with
-- the old STRING column must be reloaded (DROP TABLE v_use_case_members_raw first).
CREATE TABLE IF NOT EXISTS v_use_case_members_raw (
  use_case_name                        STRING,
  team_member_standard_identifier_list ARRAY<STRING>
)

-- COMMAND ----------

-- DBTITLE 1,N4 · v_use_case_members
-- One row per (use case, member ID). Array elements are trimmed and lowercased; an element holding several IDs
-- ("a, b") is split on anything other than letters, digits and @ . _ -.
CREATE OR REPLACE TABLE v_use_case_members AS
SELECT DISTINCT trim(r.use_case_name) AS use_case_name, lower(trim(f.member_id)) AS member_id
FROM v_use_case_members_raw r
LATERAL VIEW explode(COALESCE(r.team_member_standard_identifier_list, CAST(array() AS ARRAY<STRING>))) e AS raw_id
LATERAL VIEW explode(split(COALESCE(e.raw_id, ''), '[^A-Za-z0-9@._-]+')) f AS member_id
WHERE trim(f.member_id) <> '' AND trim(r.use_case_name) <> ''

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N4 · v_policy_use_cases
-- MAGIC Use case -> policy, from **AIR usage only**. A policy's tags are the key=value pairs on every one of its AIR
-- MAGIC billing rows in the lookback (`product_features.ai_runtime` or `serverless_gpu`); its usage on other products
-- MAGIC is left out, so a use case that never ran on AIR doesn't count. A use case matches a policy whose tag *value*
-- MAGIC equals `use_case_name`, or failing that a tag *key* (case-insensitive). Reserved rows carry no policy, so in
-- MAGIC practice these are on-demand AIR rows: a policy with no on-demand AIR usage in the lookback can't be matched.
-- MAGIC N4a counts those use cases. Reads `system.billing.usage` (the date literal matches N3's).

-- COMMAND ----------

-- DBTITLE 1,N4 · v_policy_use_cases
CREATE OR REPLACE TABLE v_policy_use_cases AS
WITH pr AS (
  SELECT u.usage_metadata.usage_policy_id AS policy_id, u.custom_tags
  FROM system.billing.usage u
  WHERE u.usage_date >= DATE '2026-05-05'  -- since minus 90 days (literal, as in N3)
    AND u.usage_metadata.usage_policy_id IS NOT NULL
    -- AIR usage only: a policy's other products (SQL, jobs, ...) don't make its use case an AIR use case
    AND (u.product_features.ai_runtime IS NOT NULL OR u.product_features.serverless_gpu IS NOT NULL)
),
n AS (
  SELECT policy_id, COUNT(*) AS billing_rows FROM pr GROUP BY 1
),
kv AS (
  SELECT policy_id, key, value, COUNT(*) AS c
  FROM pr
  LATERAL VIEW explode(custom_tags) e AS key, value
  GROUP BY 1, 2, 3
),
tags AS (
  SELECT kv.policy_id, kv.key, kv.value
  FROM kv
  JOIN n USING (policy_id)
  WHERE kv.c = n.billing_rows
),
uc AS (
  SELECT DISTINCT trim(use_case_name) AS use_case_name
  FROM v_use_case_members_raw
  WHERE trim(use_case_name) <> ''
),
m AS (
  SELECT uc.use_case_name, t.policy_id, t.key AS tag_key, t.value AS tag_value,
         IF(lower(trim(t.value)) = lower(uc.use_case_name), 'tag value', 'tag key') AS matched_on
  FROM uc
  JOIN tags t
    ON lower(trim(t.value)) = lower(uc.use_case_name)
    OR lower(trim(t.key))   = lower(uc.use_case_name)
)
-- prefer value matches: drop a use case's key matches when it has any value match
SELECT m.*
FROM m
QUALIFY matched_on = 'tag value' OR MAX(IF(matched_on = 'tag value', 1, 0)) OVER (PARTITION BY use_case_name) = 0

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N4 · v_user_policies
-- MAGIC User -> permitted policy, from the sheet: each member ID (`v_use_case_members`) is matched to a
-- MAGIC reserved-notebook `actor` that equals it or whose part before `@` equals it (case-insensitive). `use_case_unmapped` marks a membership whose use case matched no policy. N4 ignores
-- MAGIC those memberships: the use cases that count are the ones a policy's tags carry, not every name in the sheet.
-- MAGIC `policy_name` is NULL (the sheet has use cases, not policy names), so the alphabetical default isn't computed.

-- COMMAND ----------

-- DBTITLE 1,N4 · v_user_policies
CREATE OR REPLACE TABLE v_user_policies AS
WITH members AS (
  SELECT use_case_name, member_id FROM v_use_case_members
),
actors AS (
  SELECT DISTINCT actor FROM v_nb_session_policy WHERE actor IS NOT NULL
),
matched AS (
  SELECT DISTINCT a.actor, m.use_case_name
  FROM members m
  JOIN actors a
    ON m.member_id = lower(trim(a.actor))
    OR m.member_id = lower(split_part(trim(a.actor), '@', 1))
)
SELECT DISTINCT
  mt.actor                      AS user_email,
  p.policy_id,
  CAST(NULL AS STRING)          AS policy_name,
  mt.use_case_name,
  p.policy_id IS NULL           AS use_case_unmapped
FROM matched mt
LEFT JOIN (SELECT DISTINCT use_case_name, policy_id FROM v_policy_use_cases) p
  ON lower(p.use_case_name) = lower(mt.use_case_name)

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N4a. Use-case sheet coverage
-- MAGIC One row per measure. The ones that decide how far N4 gets: `use_cases_unmapped` (no policy carries that use case
-- MAGIC as a tag), `use_cases_on_tag_key` (matched a tag key rather than a value: check these are right), and the
-- MAGIC reserved-notebook GPU-hours of users not found in the sheet (usually an ID-format mismatch).

-- COMMAND ----------

-- DBTITLE 1,N4a. Use-case sheet coverage
WITH uc AS (
  SELECT DISTINCT lower(trim(use_case_name)) AS uc FROM v_use_case_members_raw WHERE trim(use_case_name) <> ''
),
mapped AS (
  SELECT lower(use_case_name) AS uc, COUNT(DISTINCT policy_id) AS policies, MAX(IF(matched_on = 'tag value', 1, 0)) AS by_value
  FROM v_policy_use_cases
  GROUP BY 1
),
act AS (
  SELECT actor,
         SUM(hold_s * gpus) / 3600.0                              AS gpu_hours,
         SUM(IF(policy_id IS NULL, hold_s * gpus, 0)) / 3600.0    AS null_gpu_hours
  FROM v_nb_session_policy
  GROUP BY 1
),
listed AS (
  SELECT user_email, MAX(IF(use_case_unmapped, 1, 0)) AS incomplete, COUNT(DISTINCT policy_id) AS policies
  FROM v_user_policies
  GROUP BY 1
)
SELECT '1. use cases in sheet' AS measure, CAST(COUNT(*) AS DOUBLE) AS value FROM uc
UNION ALL SELECT '2. use cases mapped to one policy',      CAST(COUNT(*) AS DOUBLE) FROM mapped WHERE policies = 1
UNION ALL SELECT '3. use cases mapped to several policies', CAST(COUNT(*) AS DOUBLE) FROM mapped WHERE policies > 1
UNION ALL SELECT '4. use cases unmapped',                   CAST(COUNT(*) AS DOUBLE) FROM uc LEFT ANTI JOIN mapped USING (uc)
UNION ALL SELECT '5. use cases on tag key',                 CAST(COUNT(*) AS DOUBLE) FROM mapped WHERE by_value = 0
UNION ALL SELECT '6. reserved-notebook users',              CAST(COUNT(*) AS DOUBLE) FROM act
UNION ALL SELECT '7. ... found in sheet',                   CAST(COUNT(*) AS DOUBLE) FROM act JOIN listed ON listed.user_email = act.actor
UNION ALL SELECT '8. ... found, permitted set complete',    CAST(COUNT(*) AS DOUBLE) FROM act JOIN listed ON listed.user_email = act.actor WHERE incomplete = 0
UNION ALL SELECT '9. ... found, exactly one policy',        CAST(COUNT(*) AS DOUBLE) FROM act JOIN listed ON listed.user_email = act.actor WHERE incomplete = 0 AND policies = 1
UNION ALL SELECT '10. GPU-hours, users not in sheet',       ROUND(SUM(gpu_hours), 1) FROM act LEFT ANTI JOIN listed ON listed.user_email = act.actor
UNION ALL SELECT '11. NULL-policy GPU-hours, users in sheet', ROUND(SUM(null_gpu_hours), 1) FROM act JOIN listed ON listed.user_email = act.actor

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N4c. Why use cases don't map to a policy
-- MAGIC N4 finds the policy of a use case by name. It compares each use case name in the sheet with the custom tags
-- MAGIC on the AIR billing lines of each policy. This cell counts the use cases by the best match that each one got.
-- MAGIC It shows why a use case has no policy.
-- MAGIC
-- MAGIC `best_match`, from strongest to weakest:
-- MAGIC - 1: a tag value is equal to the name, and the tag is on every AIR billing line of the policy. Only these
-- MAGIC   matches count in `v_policy_use_cases`.
-- MAGIC - 2: a tag value is equal to the name, but the tag is on only some of the lines. The tag was probably added
-- MAGIC   or changed during the lookback.
-- MAGIC - 3: a tag value is equal to the name only after the removal of case, spaces and punctuation. For example,
-- MAGIC   `Fraud Detection` and `fraud-detection`.
-- MAGIC - 4: the name matches a tag key and no tag value.
-- MAGIC - 5: no match. No policy has this name on an AIR billing line in the lookback.
-- MAGIC
-- MAGIC The columns:
-- MAGIC - `use_cases`: the number of use cases with this best match.
-- MAGIC - `one_policy`: the use cases that match one policy. These give one answer.
-- MAGIC - `several_policies`: the use cases that match more than one policy.
-- MAGIC - `tag_keys`: the tag keys that held the matches. If one key holds most of them, it is the use-case key.
-- MAGIC
-- MAGIC Reads `system.billing.usage` (the date literal is the same as in N3).

-- COMMAND ----------

-- DBTITLE 1,N4c. Why use cases don't map to a policy
WITH pr AS (
  SELECT u.usage_metadata.usage_policy_id AS policy_id, u.custom_tags
  FROM system.billing.usage u
  WHERE u.usage_date >= DATE '2026-05-05'  -- since minus 90 days (literal, as in N3)
    AND u.usage_metadata.usage_policy_id IS NOT NULL
    -- AIR usage only: a policy's other products (SQL, jobs, ...) don't make its use case an AIR use case
    AND (u.product_features.ai_runtime IS NOT NULL OR u.product_features.serverless_gpu IS NOT NULL)
),
n AS (
  SELECT policy_id, COUNT(*) AS billing_rows FROM pr GROUP BY 1
),
t AS (
  SELECT kv.policy_id, kv.key, kv.value, kv.c / n.billing_rows AS share,
         regexp_replace(lower(kv.value), '[^a-z0-9]', '') AS nv,
         regexp_replace(lower(kv.key), '[^a-z0-9]', '')   AS nk
  FROM (
    SELECT policy_id, key, value, COUNT(*) AS c
    FROM pr
    LATERAL VIEW explode(custom_tags) e AS key, value
    GROUP BY 1, 2, 3
  ) kv
  JOIN n USING (policy_id)
),
uc AS (
  SELECT DISTINCT trim(use_case_name) AS use_case_name,
         regexp_replace(lower(trim(use_case_name)), '[^a-z0-9]', '') AS nu
  FROM v_use_case_members_raw
  WHERE trim(use_case_name) <> ''
),
m AS (
  SELECT uc.use_case_name, t.policy_id, t.key,
         CASE WHEN lower(trim(t.value)) = lower(uc.use_case_name) AND t.share = 1 THEN 1
              WHEN lower(trim(t.value)) = lower(uc.use_case_name)                 THEN 2
              WHEN t.nv = uc.nu                                                   THEN 3
              ELSE                                                                     4 END AS lvl
  FROM uc
  JOIN t ON t.nv = uc.nu OR t.nk = uc.nu
),
best AS (
  SELECT use_case_name, MIN(lvl) AS lvl FROM m GROUP BY 1
),
per AS (
  SELECT uc.use_case_name,
         COALESCE(b.lvl, 5)                                     AS lvl,
         COUNT(DISTINCT IF(m.lvl = b.lvl, m.policy_id, NULL))   AS policies,
         collect_set(IF(m.lvl = b.lvl, m.key, NULL))            AS keys
  FROM uc
  LEFT JOIN best b USING (use_case_name)
  LEFT JOIN m ON m.use_case_name = uc.use_case_name
  GROUP BY 1, 2
)
SELECT CASE lvl WHEN 1 THEN '1. exact, every billing row (N4 today)'
                WHEN 2 THEN '2. exact, some rows only'
                WHEN 3 THEN '3. same ignoring case/punctuation'
                WHEN 4 THEN '4. tag key only'
                ELSE        '5. no match' END                  AS best_match,
       COUNT(*)                                                AS use_cases,
       SUM(IF(policies = 1, 1, 0))                             AS one_policy,
       SUM(IF(policies > 1, 1, 0))                             AS several_policies,
       array_sort(array_distinct(flatten(collect_list(keys)))) AS tag_keys
FROM per
GROUP BY lvl
ORDER BY lvl

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N4d. Users found in the sheet, by number of use cases
-- MAGIC Even with every use case mapped, a user in several use cases has several permitted policies, so 'only permitted
-- MAGIC policy' can't decide their holds. `null_gpu_hours` in the '1' row is the most that rule could resolve.

-- COMMAND ----------

-- DBTITLE 1,N4d. Users found in the sheet, by number of use cases
WITH m AS (
  SELECT user_email,
         COUNT(DISTINCT use_case_name)          AS use_cases,
         COUNT(DISTINCT policy_id)              AS policies,
         MAX(IF(use_case_unmapped, 1, 0))       AS incomplete
  FROM v_user_policies
  GROUP BY 1
),
a AS (
  SELECT actor,
         SUM(hold_s * gpus) / 3600.0                            AS gpu_hours,
         SUM(IF(policy_id IS NULL, hold_s * gpus, 0)) / 3600.0  AS null_gpu_hours
  FROM v_nb_session_policy
  GROUP BY 1
)
SELECT CASE WHEN m.use_cases = 1 THEN '1'
            WHEN m.use_cases = 2 THEN '2'
            WHEN m.use_cases <= 5 THEN '3-5'
            ELSE '6+' END                  AS use_cases_per_user,
       COUNT(*)                            AS users,
       SUM(m.incomplete)                   AS users_with_unmapped_use_case,
       ROUND(SUM(a.gpu_hours), 1)          AS gpu_hours,
       ROUND(SUM(a.null_gpu_hours), 1)     AS null_gpu_hours
FROM a
JOIN m ON m.user_email = a.actor
GROUP BY 1
ORDER BY 1

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N4 · v_nb_session_policy_resolved
-- MAGIC N3's rows with `resolution`, the rule that decided `resolved_policy_id`:
-- MAGIC - 'billing evidence, permitted': N3's policy, which one of the user's use cases carries. Strongest.
-- MAGIC - 'billing evidence, untagged use cases': N3's policy isn't among the user's, but the user is also in use cases
-- MAGIC   that matched no policy, so it may belong to one of those. N3's answer kept.
-- MAGIC - 'only permitted policy': the user's one policy, from their use cases that a policy's tags carry. Use cases
-- MAGIC   that matched no policy are ignored (`permitted_incomplete` marks those users).
-- MAGIC - 'no tagged use case': none of the user's use cases matched a policy, and N3 found none. Unresolved (NULL).
-- MAGIC - 'several permitted, none evidenced': unresolved (NULL). `default_guess_policy_id` is the alphabetically first
-- MAGIC   policy by name when names are known (not from the use-case sheet).
-- MAGIC - 'billing evidence, not permitted': N3's policy isn't among the user's, and they have several. Unresolved (NULL).
-- MAGIC - 'user not in list': N3's answer kept.
-- MAGIC
-- MAGIC Ignoring the unmatched use cases has one blind spot: reserved usage carries no policy on its billing rows, so a
-- MAGIC policy used only on the reservation never shows its tags, and its use case counts as unmatched. N4e lists the
-- MAGIC users this could affect.
-- MAGIC
-- MAGIC Membership is as of the sheet, not history: a change during the window can make a rule wrong for the earlier
-- MAGIC period. A4 and A5 use `resolved_policy_id`.

-- COMMAND ----------

-- DBTITLE 1,N4 · v_nb_session_policy_resolved
CREATE OR REPLACE TABLE v_nb_session_policy_resolved AS
WITH up AS (
  SELECT DISTINCT lower(trim(user_email)) AS actor_key, NULLIF(trim(policy_id), '') AS policy_id, policy_name,
         COALESCE(use_case_unmapped, false) AS use_case_unmapped
  FROM v_user_policies
  WHERE user_email IS NOT NULL
),
per_user AS (
  SELECT actor_key,
         COUNT(DISTINCT policy_id)                                         AS permitted_policies,
         MIN(policy_id)                                                    AS any_policy,
         min_by(policy_id, lower(policy_name))                             AS first_by_name,
         MAX(use_case_unmapped)                                            AS incomplete
  FROM up
  GROUP BY 1
),
r AS (
  SELECT s.*,
         u.permitted_policies,
         u.any_policy,
         u.first_by_name,
         COALESCE(u.incomplete, false)                 AS permitted_incomplete,
         u.actor_key IS NOT NULL                       AS in_list,
         ok.policy_id IS NOT NULL                      AS n3_policy_permitted
  FROM v_nb_session_policy s
  LEFT JOIN per_user u ON u.actor_key = lower(trim(s.actor))
  LEFT JOIN (SELECT DISTINCT actor_key, policy_id FROM up WHERE policy_id IS NOT NULL) ok
    ON ok.actor_key = lower(trim(s.actor)) AND ok.policy_id = s.policy_id
)
SELECT r.* EXCEPT (any_policy, first_by_name, in_list),
       CASE WHEN NOT r.in_list                                THEN 'user not in list'
            WHEN r.n3_policy_permitted                         THEN 'billing evidence, permitted'
            WHEN r.permitted_incomplete AND r.policy_id IS NOT NULL THEN 'billing evidence, untagged use cases'
            WHEN r.permitted_policies = 1                      THEN 'only permitted policy'
            WHEN r.permitted_policies = 0                      THEN 'no tagged use case'
            WHEN r.policy_id IS NOT NULL                       THEN 'billing evidence, not permitted'
            ELSE                                                    'several permitted, none evidenced' END AS resolution,
       CASE WHEN NOT r.in_list                                THEN r.policy_id
            WHEN r.n3_policy_permitted                         THEN r.policy_id
            WHEN r.permitted_incomplete AND r.policy_id IS NOT NULL THEN r.policy_id
            WHEN r.permitted_policies = 1                      THEN r.any_policy
            ELSE NULL END                                                                                  AS resolved_policy_id,
       IF(r.in_list AND r.permitted_policies > 1 AND r.policy_id IS NULL,
          r.first_by_name, NULL)                                                                           AS default_guess_policy_id
FROM r

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N4b. Reserved notebook GPU-hours by resolution
-- MAGIC N3 leaves a hold without a policy when its notebook has no billing line that carries a policy. N4 then takes
-- MAGIC the policy from the user. The sheet gives the user's use cases, and each use case gives a policy. This cell
-- MAGIC shows how many GPU-hours each rule decided.
-- MAGIC
-- MAGIC Read `n3_was_null_gpu_hours` first. It counts only the hours that N3 left without a policy, so it shows where
-- MAGIC that gap went:
-- MAGIC - 'only permitted policy': the user has one candidate policy. These hours now have a policy.
-- MAGIC - 'several permitted, none evidenced': the user has several candidate policies. These hours have no policy.
-- MAGIC - 'no tagged use case': none of the user's use cases matched a policy. These hours have no policy.
-- MAGIC - 'user not in list': the sheet does not have the user. These hours have no policy.
-- MAGIC
-- MAGIC The other columns:
-- MAGIC - `gpu_hours`: all reserved notebook GPU-hours with this resolution.
-- MAGIC - `n3_overridden_gpu_hours`: N3 found a policy that the user's use cases do not allow. N4 replaced it or
-- MAGIC   removed it.
-- MAGIC - `guess_gpu_hours`: the hours that the alphabetical default would decide. It stays 0 while the sheet has no
-- MAGIC   policy names.

-- COMMAND ----------

-- DBTITLE 1,N4b. Reserved notebook GPU-hours by resolution
SELECT resolution,
       COUNT(DISTINCT actor)                                                   AS users,
       COUNT(DISTINCT notebook_id)                                             AS notebooks,
       COUNT(*)                                                                AS holds,
       ROUND(SUM(hold_s * gpus) / 3600.0, 1)                                   AS gpu_hours,
       ROUND(SUM(IF(policy_id IS NULL, hold_s * gpus, 0)) / 3600.0, 1)         AS n3_was_null_gpu_hours,
       ROUND(SUM(IF(policy_id IS NOT NULL AND NOT n3_policy_permitted
                    AND resolved_policy_id IS DISTINCT FROM policy_id, hold_s * gpus, 0)) / 3600.0, 1) AS n3_overridden_gpu_hours,
       ROUND(SUM(IF(default_guess_policy_id IS NOT NULL, hold_s * gpus, 0)) / 3600.0, 1) AS guess_gpu_hours
FROM v_nb_session_policy_resolved
GROUP BY 1
ORDER BY gpu_hours DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N4b chart. What each rule of N4 decides
-- MAGIC One row for each resolution. `▓` hours have a policy after N4. `▒` hours have no policy.
-- MAGIC
-- MAGIC `all hours` has all the reserved notebook GPU-hours. `hours that N3 left with no policy` has only the hours
-- MAGIC that N3 left with no policy, so it shows where that gap went. The two bars have the same scale. The longest
-- MAGIC bar is 30 characters.

-- COMMAND ----------

-- DBTITLE 1,N4b chart. What each rule of N4 decides
WITH r AS (
  SELECT resolution,
         SUM(IF(resolved_policy_id IS NOT NULL, hold_s * gpus, 0)) / 3600.0                       AS with_policy,
         SUM(IF(resolved_policy_id IS NULL, hold_s * gpus, 0)) / 3600.0                           AS no_policy,
         SUM(IF(policy_id IS NULL AND resolved_policy_id IS NOT NULL, hold_s * gpus, 0)) / 3600.0 AS gap_with_policy,
         SUM(IF(policy_id IS NULL AND resolved_policy_id IS NULL, hold_s * gpus, 0)) / 3600.0     AS gap_no_policy
  FROM v_nb_session_policy_resolved
  GROUP BY 1
),
n AS (
  -- the lengths in characters. The longest bar is 30 characters, and the two bars have the same scale.
  SELECT r.*,
         CAST(ROUND(r.with_policy / s.per_char) AS INT)                       AS c1,
         CAST(ROUND((r.with_policy + r.no_policy) / s.per_char) AS INT)       AS c2,
         CAST(ROUND(r.gap_with_policy / s.per_char) AS INT)                   AS g1,
         CAST(ROUND((r.gap_with_policy + r.gap_no_policy) / s.per_char) AS INT) AS g2
  FROM r
  CROSS JOIN (SELECT NULLIF(MAX(with_policy + no_policy), 0) / 30.0 AS per_char FROM r) s
)
SELECT resolution,
       ROUND(with_policy + no_policy, 1)                   AS gpu_hours,
       concat(repeat('▓', c1), repeat('▒', c2 - c1))       AS `all hours`,
       ROUND(gap_with_policy + gap_no_policy, 1)           AS n3_was_null_gpu_hours,
       concat(repeat('▓', g1), repeat('▒', g2 - g1))       AS `hours that N3 left with no policy`
FROM n
ORDER BY with_policy + no_policy DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N4e. Users with use cases that match no policy
-- MAGIC One row per user N4 ignored a use case for, biggest first: their use cases that map to a policy, and the ones
-- MAGIC that don't (`unmapped_use_cases`). `null_gpu_hours` had no policy from N3; `resolved_gpu_hours` has one after
-- MAGIC N4. If an ignored use case is really the one the user ran under, that row's answer is wrong.

-- COMMAND ----------

-- DBTITLE 1,N4e. Users with use cases that match no policy
WITH h AS (
  SELECT actor,
         COUNT(*)                                                         AS holds,
         ROUND(SUM(hold_s * gpus) / 3600.0, 1)                            AS gpu_hours,
         ROUND(SUM(IF(policy_id IS NULL, hold_s * gpus, 0)) / 3600.0, 1)  AS null_gpu_hours,
         ROUND(SUM(IF(resolved_policy_id IS NOT NULL, hold_s * gpus, 0)) / 3600.0, 1) AS resolved_gpu_hours
  FROM v_nb_session_policy_resolved
  WHERE permitted_incomplete
  GROUP BY 1
),
u AS (
  SELECT user_email,
         COUNT(DISTINCT policy_id)                                                 AS mapped_policies,
         sort_array(collect_set(IF(NOT use_case_unmapped, use_case_name, NULL)))   AS mapped_use_cases,
         sort_array(collect_set(IF(use_case_unmapped, use_case_name, NULL)))       AS unmapped_use_cases
  FROM v_user_policies
  GROUP BY 1
)
SELECT h.actor, h.holds, h.gpu_hours, h.null_gpu_hours, h.resolved_gpu_hours,
       u.mapped_policies, u.mapped_use_cases, u.unmapped_use_cases
FROM h
LEFT JOIN u ON lower(trim(u.user_email)) = lower(trim(h.actor))
ORDER BY h.gpu_hours DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## N5. Teams
-- MAGIC When the policy (or use case) can't be pinned down, the team is the next best unit. A use case's team is the
-- MAGIC prefix its `use_case_name` starts with (case-insensitive, longest prefix first), from `v_team_prefixes`; a use
-- MAGIC case matching no prefix is team 'other'. A user's teams are their use cases' teams. A4 then gives every job run
-- MAGIC and notebook hold a team: from its policy's use cases if they're all one team, else from its user if all of
-- MAGIC that user's use cases are one team.
-- MAGIC
-- MAGIC `v_team_prefixes` is an **input**, kept out of the committed notebook: insert the team prefixes once, e.g.
-- MAGIC `INSERT INTO v_team_prefixes VALUES ('<prefix-a>'), ('<prefix-b>')`. Left empty, every use case is 'other'.

-- COMMAND ----------

-- DBTITLE 1,N5 · v_team_prefixes (input)
-- Insert the team prefixes once (they're customer-specific, so they aren't committed here):
--   INSERT INTO v_team_prefixes VALUES ('<prefix-a>'), ('<prefix-b>');
-- This cell only creates an empty table if none exists, so it never overwrites the list.
CREATE TABLE IF NOT EXISTS v_team_prefixes (prefix STRING)

-- COMMAND ----------

-- DBTITLE 1,N5 · v_use_case_teams
CREATE OR REPLACE TABLE v_use_case_teams AS
SELECT uc.use_case_name,
       COALESCE(max_by(lower(trim(p.prefix)), length(trim(p.prefix))), 'other') AS team
FROM (
  SELECT DISTINCT trim(use_case_name) AS use_case_name
  FROM v_use_case_members_raw
  WHERE trim(use_case_name) <> ''
) uc
LEFT JOIN v_team_prefixes p
  ON trim(p.prefix) <> ''
 AND startswith(lower(uc.use_case_name), lower(trim(p.prefix)))
GROUP BY 1

-- COMMAND ----------

-- DBTITLE 1,N5 · v_policy_teams
-- Policy -> team(s), through the use cases N4 matched to the policy.
CREATE OR REPLACE TABLE v_policy_teams AS
SELECT DISTINCT p.policy_id, t.team
FROM v_policy_use_cases p
JOIN v_use_case_teams t USING (use_case_name)

-- COMMAND ----------

-- DBTITLE 1,N5 · v_run_as
-- Each reserved job run's run-as identity, as in A3d: the job's run_as as of run start (system.lakeflow.jobs), or the
-- submitRun caller for one-time runs.
CREATE OR REPLACE TABLE v_run_as AS
WITH job_run_as AS (
  SELECT r.run_id, j.run_as
  FROM v_run_policy r
  JOIN system.lakeflow.jobs j ON j.job_id = r.job_key
  WHERE r.key_type = 'job'
  QUALIFY ROW_NUMBER() OVER (PARTITION BY r.run_id
                             ORDER BY IF(j.change_time <= r.run_start, j.change_time, NULL) DESC NULLS LAST,
                                      j.change_time) = 1
)
SELECT r.run_id,
       COALESCE(ja.run_as, IF(r.key_type = 'run', r.policy_actor, NULL)) AS run_as,
       CASE WHEN ja.run_as IS NOT NULL THEN 'job run_as'
            WHEN r.key_type = 'run'    THEN 'submitRun caller' END    AS run_as_source
FROM v_run_policy r
LEFT JOIN job_run_as ja USING (run_id)

-- COMMAND ----------

-- DBTITLE 1,N5 · v_user_teams
-- Identity -> team(s): notebook users and job run-as identities matched to sheet members, whole or by the part
-- before @ (as in v_user_policies).
CREATE OR REPLACE TABLE v_user_teams AS
WITH ids AS (
  SELECT DISTINCT actor AS identity FROM v_nb_session_policy WHERE actor IS NOT NULL
  UNION
  SELECT DISTINCT run_as FROM v_run_as WHERE run_as IS NOT NULL
)
SELECT DISTINCT lower(trim(i.identity)) AS identity_key, i.identity, m.use_case_name, t.team
FROM v_use_case_members m
JOIN ids i
  ON m.member_id = lower(trim(i.identity))
  OR m.member_id = lower(split_part(trim(i.identity), '@', 1))
JOIN v_use_case_teams t USING (use_case_name)

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### N5a. Teams per use case and per user
-- MAGIC Use cases and users per team, and users whose use cases span several teams (A4 can't give those a team
-- MAGIC from the user alone). Counts only.

-- COMMAND ----------

-- DBTITLE 1,N5a. Teams per use case and per user
WITH uc AS (
  SELECT t.team, t.use_case_name, MAX(IF(p.policy_id IS NOT NULL, 1, 0)) AS has_policy
  FROM v_use_case_teams t
  LEFT JOIN v_policy_use_cases p USING (use_case_name)
  GROUP BY 1, 2
),
ut AS (
  SELECT identity_key, COUNT(DISTINCT team) AS teams, MIN(team) AS team FROM v_user_teams GROUP BY 1
)
SELECT team, use_cases, use_cases_with_policy, users_only_this_team
FROM (SELECT team, COUNT(*) AS use_cases, SUM(has_policy) AS use_cases_with_policy FROM uc GROUP BY 1) a
FULL JOIN (SELECT team, COUNT(*) AS users_only_this_team FROM ut WHERE teams = 1 GROUP BY 1) b USING (team)
UNION ALL
SELECT '(users in several teams)', NULL, NULL, COUNT(*) FROM ut WHERE teams > 1
ORDER BY team

-- COMMAND ----------

-- MAGIC %md
-- MAGIC # Part A (cont.): tags and DBUs, jobs and notebooks
-- MAGIC ## A4 · v_attributed
-- MAGIC `v_attributed`: one row per charged unit: a reserved task run (A3) or a reserved notebook hold row (N4's
-- MAGIC `resolved_policy_id`, with unit_id = session#hold). A4 to A7 and B1 read from it. Three cells build it.
-- MAGIC
-- MAGIC **`v_attributed_raw`** has the units as the audit and the timeline give them. `hold_end` is the end of the
-- MAGIC hold. The hold of a job run is the last `hold_s` seconds before `hold_end`.
-- MAGIC
-- MAGIC `identity` is the job's run-as (N5 · v_run_as) or the notebook's attaching user. `team`, in order:
-- MAGIC - 'policy use case': the unit's policy carries use cases of exactly one team (N5 · v_policy_teams).
-- MAGIC - 'only team of user': the identity's use cases in the sheet are all one team (N5 · v_user_teams).
-- MAGIC - 'user in several teams' / 'user not in sheet' / 'no identity': no team (NULL).
-- MAGIC
-- MAGIC **`v_job_holds`** has the time when each job run is on its nodes. The reservation has `reserved_gpus` /
-- MAGIC `nb_gpus` nodes, and no more exist. But the Jobs execution time of an AIR task starts when the run is
-- MAGIC submitted. If no node is free, the run waits, and the timeline counts that time too. So the runs can add up
-- MAGIC to more nodes than the reservation has, and a team can get a charge for nodes that it did not have. This
-- MAGIC cell removes that time:
-- MAGIC 1. It finds each moment when the job runs and the notebook holds together count more nodes than the
-- MAGIC    reservation has.
-- MAGIC 2. At that moment, the notebook holds count first. A notebook hold starts at a successful attach, so the
-- MAGIC    session has its node.
-- MAGIC 3. Then the job runs count, the oldest first. A run counts if all its nodes fit in the reservation.
-- MAGIC 4. A run that does not fit waits. That time is not in `v_job_holds`.
-- MAGIC
-- MAGIC Per a code reading (not verified hands-on), the scheduler gives out the nodes of a reservation in this
-- MAGIC order. No record shows the real start of a run, so the cell can give a wait to the wrong run. The count at
-- MAGIC each moment is correct: it is never more than the reservation.
-- MAGIC
-- MAGIC **`v_attributed`** is `v_attributed_raw` with the corrected hold of each job run:
-- MAGIC - `hold_s`: the seconds on the nodes. Every cell below uses it.
-- MAGIC - `counted_hold_s`: the hold before the correction.
-- MAGIC - `wait_s`: the time that the correction removed. It is 0 for a notebook hold.

-- COMMAND ----------

-- DBTITLE 1,A4 · v_attributed_raw
CREATE OR REPLACE TABLE v_attributed_raw AS
WITH units AS (
  SELECT 'job' AS workload, r.key_type, r.job_key AS workload_key, CAST(r.run_id AS STRING) AS unit_id,
         r.run_start AS start_time, r.policy_id, r.gpus, r.gpus_assumed, r.hold_s, ra.run_as AS identity,
         -- the hold ends at run_end, minus cleanup when hold_basis = 'execution'
         timestampadd(SECOND, -CAST(IF(p.hold_basis = 'execution', COALESCE(r.cleanup_s, 0), 0) AS INT), r.run_end) AS hold_end
  FROM v_run_policy r
  CROSS JOIN v_params p
  LEFT JOIN v_run_as ra USING (run_id)
  UNION ALL
  SELECT 'notebook', 'notebook', notebook_id, concat(session_id, '#', island),
         hold_start, resolved_policy_id, gpus, true, hold_s, actor,
         timestampadd(SECOND, CAST(hold_s AS INT), hold_start)
  FROM v_nb_session_policy_resolved
),
pt AS (
  SELECT policy_id, MIN(team) AS team, COUNT(DISTINCT team) AS teams FROM v_policy_teams GROUP BY 1
),
ut AS (
  SELECT identity_key, MIN(team) AS team, COUNT(DISTINCT team) AS teams FROM v_user_teams GROUP BY 1
)
SELECT u.*,
       CASE WHEN pt.teams = 1 THEN pt.team
            WHEN ut.teams = 1 THEN ut.team END                AS team,
       CASE WHEN pt.teams = 1          THEN 'policy use case'
            WHEN ut.teams = 1          THEN 'only team of user'
            WHEN ut.teams > 1          THEN 'user in several teams'
            WHEN u.identity IS NULL    THEN 'no identity'
            ELSE                            'user not in sheet' END AS team_basis
FROM units u
LEFT JOIN pt ON pt.policy_id = u.policy_id
LEFT JOIN ut ON ut.identity_key = lower(trim(u.identity))

-- COMMAND ----------

-- DBTITLE 1,A4 · v_job_holds
CREATE OR REPLACE TABLE v_job_holds AS
WITH iv AS (
  -- one interval of whole nodes per unit: a job run, or a notebook hold with all its rows
  SELECT a.workload, a.unit_id,
         MIN(timestampadd(SECOND, -CAST(a.hold_s AS INT), a.hold_end)) AS start_time,
         MAX(a.hold_end)                                               AS end_time,
         CAST(CEIL(ROUND(SUM(a.gpus / p.nb_gpus), 6)) AS INT)          AS nodes
  FROM v_attributed_raw a
  CROSS JOIN v_params p
  WHERE a.hold_s > 0 AND a.hold_end IS NOT NULL
  GROUP BY 1, 2
),
ev AS (
  SELECT start_time AS t, IF(workload = 'job', nodes, 0) AS dj, IF(workload = 'notebook', nodes, 0) AS dn FROM iv
  UNION ALL
  SELECT end_time, IF(workload = 'job', -nodes, 0), IF(workload = 'notebook', -nodes, 0) FROM iv
),
steps AS (
  -- the two counts after every change at an instant, and the instant of the next change
  SELECT t,
         SUM(SUM(dj)) OVER (ORDER BY t) AS job_nodes,
         SUM(SUM(dn)) OVER (ORDER BY t) AS nb_nodes,
         LEAD(t) OVER (ORDER BY t)      AS next_t
  FROM ev
  GROUP BY t
),
hot AS (
  -- the steps where the count is above the reservation
  SELECT s.t, s.next_t, CAST(s.nb_nodes AS INT) AS nb_nodes, CAST(p.reserved_gpus / p.nb_gpus AS INT) AS cap
  FROM steps s
  CROSS JOIN v_params p
  WHERE s.next_t IS NOT NULL AND s.job_nodes + s.nb_nodes > p.reserved_gpus / p.nb_gpus
),
present AS (
  -- the job runs in each such step, the oldest first
  SELECT h.t, h.next_t, h.nb_nodes, h.cap,
         sort_array(collect_list(named_struct('start_time', j.start_time, 'unit_id', j.unit_id, 'nodes', j.nodes))) AS runs
  FROM hot h
  JOIN iv j ON j.workload = 'job' AND j.start_time <= h.t AND j.end_time > h.t
  GROUP BY h.t, h.next_t, h.nb_nodes, h.cap
),
placed AS (
  -- the notebook holds count first; then each run, the oldest first, counts if all its nodes fit in the reservation
  SELECT t, next_t,
         aggregate(runs,
                   named_struct('used', nb_nodes, 'waiting', CAST(array() AS ARRAY<STRING>)),
                   (acc, x) -> IF(acc.used + x.nodes <= cap,
                                  named_struct('used', acc.used + x.nodes, 'waiting', acc.waiting),
                                  named_struct('used', acc.used, 'waiting', concat(acc.waiting, array(x.unit_id)))),
                   acc -> acc.waiting) AS waiting
  FROM present
),
waits AS (
  SELECT w.unit_id, p.t AS wait_start, p.next_t AS wait_end
  FROM placed p
  LATERAL VIEW explode(p.waiting) w AS unit_id
),
cuts AS (
  -- the time before each wait step: from the end of the wait step before it, or from the start of the run
  SELECT w.unit_id,
         COALESCE(LAG(w.wait_end) OVER (PARTITION BY w.unit_id ORDER BY w.wait_start), j.start_time) AS start_time,
         w.wait_start                                                                              AS end_time
  FROM waits w
  JOIN iv j ON j.workload = 'job' AND j.unit_id = w.unit_id
  UNION ALL
  -- the time after the last wait step
  SELECT w.unit_id, MAX(w.wait_end), MAX(j.end_time)
  FROM waits w
  JOIN iv j ON j.workload = 'job' AND j.unit_id = w.unit_id
  GROUP BY w.unit_id
  UNION ALL
  -- a run that never waits
  SELECT j.unit_id, j.start_time, j.end_time
  FROM iv j
  LEFT ANTI JOIN waits w ON w.unit_id = j.unit_id
  WHERE j.workload = 'job'
)
SELECT unit_id, start_time, end_time
FROM cuts
WHERE end_time > start_time

-- COMMAND ----------

-- DBTITLE 1,A4 · v_attributed
CREATE OR REPLACE TABLE v_attributed AS
WITH held AS (
  SELECT unit_id, SUM(TIMESTAMPDIFF(SECOND, start_time, end_time)) AS held_s
  FROM v_job_holds
  GROUP BY 1
),
x AS (
  SELECT r.*,
         -- a job run keeps its time in v_job_holds; a run with no row there waited for all of its time
         CASE WHEN r.workload = 'job' AND r.hold_s > 0 AND r.hold_end IS NOT NULL
              THEN LEAST(COALESCE(h.held_s, 0), r.hold_s)
              ELSE r.hold_s END AS kept_s
  FROM v_attributed_raw r
  LEFT JOIN held h ON r.workload = 'job' AND h.unit_id = r.unit_id
)
SELECT workload, key_type, workload_key, unit_id, start_time, policy_id, gpus, gpus_assumed,
       kept_s          AS hold_s,
       identity, hold_end, team, team_basis,
       hold_s          AS counted_hold_s,
       hold_s - kept_s AS wait_s
FROM x

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A4 chart 1. The count of nodes before and after the correction
-- MAGIC ![Example: the wait that v_job_holds takes out of the job runs](./figures/a4_job_wait.png)
-- MAGIC
-- MAGIC The figure shows example data. The two cells below draw the same from the tables of this workspace. Chart 1
-- MAGIC is the upper plot of the figure, with the time from top to bottom. Chart 2 is the lower plot.
-- MAGIC
-- MAGIC Chart 1 shows the correction of `v_job_holds` on one day. It picks the day with the largest count before the
-- MAGIC correction. To draw a different day, put it in `cfg` at the top of the cell.
-- MAGIC
-- MAGIC One row for each hour of the day. The row shows the moment in that hour with the largest count before the
-- MAGIC correction (`at`). In the bar, one character is one node:
-- MAGIC - `▓`: the nodes of the notebook holds. They count first.
-- MAGIC - `█`: the nodes of the job runs that have their nodes.
-- MAGIC - `░`: free nodes. `▓`, `█` and `░` together are as long as the reservation (`reserved_nodes`).
-- MAGIC - `▒`: the nodes of the job runs that wait. They come after the reservation. The correction takes them out.
-- MAGIC
-- MAGIC `count_before` is the count that the timeline gives. `count_after` is the count after the correction. It is
-- MAGIC never more than `reserved_nodes`.

-- COMMAND ----------

-- DBTITLE 1,A4 chart 1. The count of nodes before and after the correction
WITH cfg AS (
  SELECT CAST(NULL AS DATE) AS day   -- to draw one day, put it here in place of NULL, such as DATE '2026-09-15'
),
iv AS (
  -- the units before the correction, as A4 · v_job_holds reads them: whole nodes, from the start of the counted time
  SELECT a.workload, a.unit_id,
         MIN(timestampadd(SECOND, -CAST(a.hold_s AS INT), a.hold_end)) AS start_time,
         MAX(a.hold_end)                                               AS end_time,
         CAST(CEIL(ROUND(SUM(a.gpus / p.nb_gpus), 6)) AS INT)          AS nodes
  FROM v_attributed_raw a
  CROSS JOIN v_params p
  WHERE a.hold_s > 0 AND a.hold_end IS NOT NULL
  GROUP BY 1, 2
),
ev AS (
  -- each change of three counts: the notebook nodes, the job nodes before the correction, the job nodes after it
  SELECT start_time AS t,
         IF(workload = 'notebook', nodes, 0) AS d_nb, IF(workload = 'job', nodes, 0) AS d_counted, 0 AS d_job
  FROM iv
  UNION ALL
  SELECT end_time, IF(workload = 'notebook', -nodes, 0), IF(workload = 'job', -nodes, 0), 0 FROM iv
  UNION ALL
  SELECT h.start_time, 0, 0, j.nodes FROM v_job_holds h JOIN iv j ON j.workload = 'job' AND j.unit_id = h.unit_id
  UNION ALL
  SELECT h.end_time, 0, 0, -j.nodes FROM v_job_holds h JOIN iv j ON j.workload = 'job' AND j.unit_id = h.unit_id
),
steps AS (
  -- the three counts after every change, and the time of the next change
  SELECT t, LEAD(t) OVER (ORDER BY t)                       AS next_t,
         CAST(SUM(SUM(d_nb)) OVER (ORDER BY t) AS INT)      AS nb_nodes,
         CAST(SUM(SUM(d_counted)) OVER (ORDER BY t) AS INT) AS counted_job_nodes,
         CAST(SUM(SUM(d_job)) OVER (ORDER BY t) AS INT)     AS job_nodes
  FROM ev
  GROUP BY t
),
d AS (
  -- the day of cfg. If cfg has no day: the day with the largest count before the correction.
  SELECT COALESCE(c.day, w.day) AS day, CAST(p.reserved_gpus / p.nb_gpus AS INT) AS cap
  FROM cfg c
  CROSS JOIN v_params p
  LEFT JOIN (SELECT to_date(t) AS day FROM steps ORDER BY nb_nodes + counted_job_nodes DESC, t LIMIT 1) w ON true
  WHERE COALESCE(c.day, w.day) IS NOT NULL
),
hours AS (
  SELECT d.day, d.cap, x.i,
         timestampadd(HOUR, x.i, CAST(d.day AS TIMESTAMP))     AS hour_start,
         timestampadd(HOUR, x.i + 1, CAST(d.day AS TIMESTAMP)) AS hour_end
  FROM d
  CROSS JOIN (SELECT explode(sequence(0, 23)) AS i) x
),
worst AS (
  -- in each hour, the moment with the largest count before the correction
  SELECT h.i, GREATEST(s.t, h.hour_start) AS at, s.nb_nodes, s.counted_job_nodes, s.job_nodes,
         ROW_NUMBER() OVER (PARTITION BY h.i ORDER BY s.nb_nodes + s.counted_job_nodes DESC, s.t) AS rn
  FROM hours h
  JOIN steps s ON s.t < h.hour_end AND s.next_t > h.hour_start
)
SELECT h.day,
       date_format(h.hour_start, 'HH:mm')                                  AS hour,
       date_format(w.at, 'HH:mm')                                          AS at,
       COALESCE(w.nb_nodes, 0)                                             AS notebook_nodes,
       COALESCE(w.job_nodes, 0)                                            AS job_nodes,
       COALESCE(w.counted_job_nodes - w.job_nodes, 0)                      AS waiting_job_nodes,
       COALESCE(w.nb_nodes + w.counted_job_nodes, 0)                       AS count_before,
       COALESCE(w.nb_nodes + w.job_nodes, 0)                               AS count_after,
       h.cap                                                               AS reserved_nodes,
       concat(repeat('▓', COALESCE(w.nb_nodes, 0)),
              repeat('█', COALESCE(w.job_nodes, 0)),
              repeat('░', h.cap - COALESCE(w.nb_nodes + w.job_nodes, 0)),
              repeat('▒', COALESCE(w.counted_job_nodes - w.job_nodes, 0))) AS `nodes (one character each)`
FROM hours h
LEFT JOIN worst w ON w.i = h.i AND w.rn = 1
ORDER BY h.i

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A4 chart 2. The job runs of that day, and the wait of each run
-- MAGIC One row for each job run of the same day, the oldest first. To draw a different day, put it in `cfg`, the
-- MAGIC same as in chart 1. One character is 30 minutes.
-- MAGIC - `█`: the run is on its nodes.
-- MAGIC - `▒`: the run waits, because the notebook holds and the older runs have the nodes. The correction takes this
-- MAGIC   time out.
-- MAGIC - `░`: the run is not there.
-- MAGIC
-- MAGIC A half hour with the two states shows the longer one. `wait_hours` and `hold_hours` are for the whole run,
-- MAGIC not only for this day. A run with many nodes can wait while a run that started later, with fewer nodes, has
-- MAGIC its nodes.
-- MAGIC
-- MAGIC A run can change between `█` and `▒` more than one time. The query decides at each moment, from the start
-- MAGIC order only. No record has the real start of a run, so the query can give a wait to the wrong run. The count
-- MAGIC in chart 1 is correct at each moment.

-- COMMAND ----------

-- DBTITLE 1,A4 chart 2. The job runs of that day, and the wait of each run
WITH cfg AS (
  SELECT CAST(NULL AS DATE) AS day   -- to draw one day, put it here in place of NULL, such as DATE '2026-09-15'
),
iv AS (
  -- the units before the correction, as A4 · v_job_holds reads them: whole nodes, from the start of the counted time
  SELECT a.workload, a.unit_id,
         MIN(timestampadd(SECOND, -CAST(a.hold_s AS INT), a.hold_end)) AS start_time,
         MAX(a.hold_end)                                               AS end_time,
         CAST(CEIL(ROUND(SUM(a.gpus / p.nb_gpus), 6)) AS INT)          AS nodes
  FROM v_attributed_raw a
  CROSS JOIN v_params p
  WHERE a.hold_s > 0 AND a.hold_end IS NOT NULL
  GROUP BY 1, 2
),
steps AS (
  -- the count before the correction after every change. The cell uses it only to pick the day.
  SELECT t, SUM(SUM(d)) OVER (ORDER BY t) AS counted_nodes
  FROM (SELECT start_time AS t, nodes AS d FROM iv UNION ALL SELECT end_time, -nodes FROM iv)
  GROUP BY t
),
d AS (
  -- the day of cfg. If cfg has no day: the day with the largest count before the correction.
  SELECT CAST(COALESCE(c.day, w.day) AS TIMESTAMP)                       AS day_start,
         timestampadd(DAY, 1, CAST(COALESCE(c.day, w.day) AS TIMESTAMP)) AS day_end
  FROM cfg c
  LEFT JOIN (SELECT to_date(t) AS day FROM steps ORDER BY counted_nodes DESC, t LIMIT 1) w ON true
  WHERE COALESCE(c.day, w.day) IS NOT NULL
),
runs AS (
  -- the job runs of that day
  SELECT j.unit_id, j.start_time, j.end_time, j.nodes, d.day_start
  FROM iv j
  CROSS JOIN d
  WHERE j.workload = 'job' AND j.start_time < d.day_end AND j.end_time > d.day_start
),
slots AS (
  -- the 48 half hours of the day
  SELECT x.i,
         timestampadd(MINUTE, 30 * x.i, d.day_start)       AS slot_start,
         timestampadd(MINUTE, 30 * (x.i + 1), d.day_start) AS slot_end
  FROM d
  CROSS JOIN (SELECT explode(sequence(0, 47)) AS i) x
),
cells AS (
  -- for each run and half hour: the seconds that the timeline counts, and the seconds of them on the nodes
  SELECT r.unit_id, s.i,
         GREATEST(unix_timestamp(LEAST(r.end_time, s.slot_end))
                  - unix_timestamp(GREATEST(r.start_time, s.slot_start)), 0) AS counted_s,
         -- LEAST and GREATEST ignore a NULL, so a half hour with no part of the run must give 0
         COALESCE(SUM(IF(h.unit_id IS NULL, 0, unix_timestamp(LEAST(h.end_time, s.slot_end))
                                               - unix_timestamp(GREATEST(h.start_time, s.slot_start)))), 0) AS held_s
  FROM runs r
  CROSS JOIN slots s
  LEFT JOIN v_job_holds h ON h.unit_id = r.unit_id AND h.start_time < s.slot_end AND h.end_time > s.slot_start
  GROUP BY r.unit_id, s.i, r.start_time, r.end_time, s.slot_start, s.slot_end
),
drawn AS (
  -- █ the run is on its nodes for most of the half hour, ▒ it waits for most of it, ░ the run is not there
  SELECT unit_id,
         array_join(transform(array_sort(collect_list(struct(i, CASE WHEN counted_s <= 0           THEN '░'
                                                                      WHEN held_s * 2 >= counted_s THEN '█'
                                                                      ELSE '▒' END AS c))), x -> x.c), '') AS t
  FROM cells
  GROUP BY 1
)
SELECT to_date(r.day_start)                     AS day,
       r.unit_id                                AS run_id,
       r.nodes,
       date_format(r.start_time, 'MM-dd HH:mm') AS counted_from,
       date_format(r.end_time, 'MM-dd HH:mm')   AS counted_to,
       ROUND(a.wait_s / 3600.0, 1)              AS wait_hours,
       ROUND(a.hold_s / 3600.0, 1)              AS hold_hours,
       substr(w.t, 1, 12)                       AS `00:00 to 06:00`,
       substr(w.t, 13, 12)                      AS `06:00 to 12:00`,
       substr(w.t, 25, 12)                      AS `12:00 to 18:00`,
       substr(w.t, 37, 12)                      AS `18:00 to 24:00`
FROM runs r
JOIN drawn w USING (unit_id)
LEFT JOIN v_attributed a ON a.workload = 'job' AND a.unit_id = r.unit_id
ORDER BY r.start_time, r.unit_id
LIMIT 100

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A4b. Wait time taken out of the job runs
-- MAGIC The time that `v_job_holds` removed from the job runs, per month of the run start and for all months.
-- MAGIC - `runs_with_wait`: the runs that lost time.
-- MAGIC - `counted_gpu_hours`: the GPU-hours before the correction.
-- MAGIC - `wait_gpu_hours`: the GPU-hours that the correction removed.
-- MAGIC - `gpu_hours`: the GPU-hours that the runs keep.
-- MAGIC - `succeeded_runs_with_no_hold`: the runs that succeeded and keep no time on a node. A run cannot succeed
-- MAGIC   without a node, so this must be 0 or near 0. A larger value means that the order is wrong for those runs.

-- COMMAND ----------

-- DBTITLE 1,A4b. Wait time taken out of the job runs
WITH j AS (
  SELECT date_trunc('MONTH', a.start_time) AS mon, a.gpus, a.hold_s, a.counted_hold_s, a.wait_s, r.result_state
  FROM v_attributed a
  LEFT JOIN v_run_policy r ON CAST(r.run_id AS STRING) = a.unit_id
  WHERE a.workload = 'job'
)
SELECT COALESCE(CAST(to_date(mon) AS STRING), 'all months')                               AS month,
       COUNT(*)                                                                           AS task_runs,
       SUM(IF(wait_s > 0, 1, 0))                                                          AS runs_with_wait,
       ROUND(SUM(counted_hold_s * gpus) / 3600.0, 1)                                      AS counted_gpu_hours,
       ROUND(SUM(wait_s * gpus) / 3600.0, 1)                                              AS wait_gpu_hours,
       ROUND(SUM(hold_s * gpus) / 3600.0, 1)                                              AS gpu_hours,
       SUM(IF(counted_hold_s > 0 AND hold_s = 0 AND result_state = 'SUCCEEDED', 1, 0))    AS succeeded_runs_with_no_hold
FROM j
GROUP BY ROLLUP(mon)
ORDER BY 1

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A4b chart 1. The wait per month
-- MAGIC One bar for each month of the run start. `█` is the GPU-hours that the job runs keep. `▒` is the wait that
-- MAGIC `v_job_holds` takes out. The longest bar is 40 characters. `wait_percent` is the wait as a part of the counted
-- MAGIC GPU-hours.

-- COMMAND ----------

-- DBTITLE 1,A4b chart 1. The wait per month
WITH m AS (
  SELECT date_trunc('MONTH', start_time) AS month,
         SUM(hold_s * gpus) / 3600.0     AS gpu_hours,
         SUM(wait_s * gpus) / 3600.0     AS wait_gpu_hours
  FROM v_attributed
  WHERE workload = 'job' AND counted_hold_s IS NOT NULL
  GROUP BY 1
),
s AS (
  SELECT NULLIF(MAX(gpu_hours + wait_gpu_hours), 0) / 40.0 AS per_char FROM m   -- the longest bar is 40 characters
)
SELECT to_date(m.month)                                                              AS month,
       ROUND(m.gpu_hours + m.wait_gpu_hours, 1)                                      AS counted_gpu_hours,
       ROUND(m.wait_gpu_hours, 1)                                                    AS wait_gpu_hours,
       ROUND(100 * m.wait_gpu_hours / NULLIF(m.gpu_hours + m.wait_gpu_hours, 0), 1)  AS wait_percent,
       ROUND(m.gpu_hours, 1)                                                         AS gpu_hours,
       concat(repeat('█', CAST(ROUND(m.gpu_hours / s.per_char) AS INT)),
              repeat('▒', CAST(ROUND((m.gpu_hours + m.wait_gpu_hours) / s.per_char) AS INT)
                          - CAST(ROUND(m.gpu_hours / s.per_char) AS INT)))           AS `job GPU-hours`
FROM m
CROSS JOIN s
ORDER BY m.month DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A4b chart 2. The largest count of each day, before and after
-- MAGIC One row for each day. The count is the nodes of jobs and notebooks together at one moment. One character is
-- MAGIC one node.
-- MAGIC - `█`: the largest count of the day after the correction. A7b gives the same value as `peak_nodes`.
-- MAGIC - `░`: the rest of the reservation.
-- MAGIC - `▒`: the part of the largest count before the correction that is above the reservation.
-- MAGIC
-- MAGIC No `█` bar is longer than the reservation.

-- COMMAND ----------

-- DBTITLE 1,A4b chart 2. The largest count of each day, before and after
WITH iv AS (
  -- the units before the correction, as A4 · v_job_holds reads them: whole nodes, from the start of the counted time
  SELECT a.workload, a.unit_id,
         MIN(timestampadd(SECOND, -CAST(a.hold_s AS INT), a.hold_end)) AS start_time,
         MAX(a.hold_end)                                               AS end_time,
         CAST(CEIL(ROUND(SUM(a.gpus / p.nb_gpus), 6)) AS INT)          AS nodes
  FROM v_attributed_raw a
  CROSS JOIN v_params p
  WHERE a.hold_s > 0 AND a.hold_end IS NOT NULL
  GROUP BY 1, 2
),
ev AS (
  -- each change of two counts: all the nodes before the correction, and all the nodes after it
  SELECT start_time AS t, nodes AS d_before, IF(workload = 'notebook', nodes, 0) AS d_after FROM iv
  UNION ALL
  SELECT end_time, -nodes, IF(workload = 'notebook', -nodes, 0) FROM iv
  UNION ALL
  SELECT h.start_time, 0, j.nodes FROM v_job_holds h JOIN iv j ON j.workload = 'job' AND j.unit_id = h.unit_id
  UNION ALL
  SELECT h.end_time, 0, -j.nodes FROM v_job_holds h JOIN iv j ON j.workload = 'job' AND j.unit_id = h.unit_id
),
steps AS (
  -- the two counts after every change, and the time of the next change
  SELECT t, LEAD(t) OVER (ORDER BY t)                      AS next_t,
         CAST(SUM(SUM(d_before)) OVER (ORDER BY t) AS INT) AS count_before,
         CAST(SUM(SUM(d_after)) OVER (ORDER BY t) AS INT)  AS count_after
  FROM ev
  GROUP BY t
),
days AS (
  SELECT explode(sequence(to_date(since), to_date(until), INTERVAL 1 DAY)) AS day FROM v_params
),
m AS (
  -- the largest value of each count in each day
  SELECT d.day, COALESCE(MAX(s.count_before), 0) AS count_before, COALESCE(MAX(s.count_after), 0) AS count_after
  FROM days d
  LEFT JOIN steps s ON s.t < timestampadd(DAY, 1, CAST(d.day AS TIMESTAMP)) AND s.next_t > CAST(d.day AS TIMESTAMP)
  GROUP BY 1
)
SELECT m.day, m.count_before, m.count_after, c.cap AS reserved_nodes,
       concat(repeat('█', m.count_after),
              repeat('░', c.cap - m.count_after),
              repeat('▒', m.count_before - GREATEST(m.count_after, c.cap))) AS `nodes (one character each)`
FROM m
CROSS JOIN (SELECT CAST(reserved_gpus / nb_gpus AS INT) AS cap FROM v_params) c
ORDER BY m.day DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A4c. Check of the wait: can each run have this wait?
-- MAGIC Per a code reading (not verified hands-on), the scheduler does not take a node from a run that has its nodes.
-- MAGIC The one exception in the code is a workspace with priority classes. So a real run waits at its start only,
-- MAGIC and then it stays on its nodes to its end.
-- MAGIC
-- MAGIC `v_job_holds` decides again at each moment, so it can give a run a wait that no real run has. This cell
-- MAGIC counts the job runs by the shape of their wait.
-- MAGIC
-- MAGIC `wait_shape`:
-- MAGIC - '1. no wait': the correction removes no time.
-- MAGIC - '2. waits at its start only': the run waits, and then it has its nodes to its end. A real run can have
-- MAGIC   this wait.
-- MAGIC - '3. loses its nodes after it had them': the run is on its nodes, and then it waits. A real run cannot have
-- MAGIC   this wait. The count at each moment is correct, but a part of the wait is on the wrong run.
-- MAGIC - '4. no time on a node, succeeded': the correction removes all the time of a run that succeeded. A run
-- MAGIC   cannot succeed without a node, so the order is wrong for these runs. A4d shows them.
-- MAGIC - '5. no time on a node, not succeeded': the run did not succeed, and it keeps no time. This can be correct,
-- MAGIC   because a run can end while it waits.
-- MAGIC
-- MAGIC The columns:
-- MAGIC - `task_runs`: the runs with this shape. A run with no counted time is not in this cell.
-- MAGIC - `counted_gpu_hours`: their GPU-hours before the correction.
-- MAGIC - `wait_gpu_hours`: the GPU-hours that the correction removes from them.
-- MAGIC - `gpu_hours`: the GPU-hours that they keep.
-- MAGIC
-- MAGIC Compare `wait_gpu_hours` of rows 3 and 4 with the total. A small part means that the order of the correction
-- MAGIC is near the order of the scheduler. A large part means that much of the wait is on the wrong runs. Part C
-- MAGIC compares the wait with a record of each run.

-- COMMAND ----------

-- DBTITLE 1,A4c. Check of the wait: can each run have this wait?
WITH j AS (
  -- each job run with its counted time, and its parts on the nodes (A4 · v_job_holds)
  SELECT a.unit_id, a.gpus, a.counted_hold_s, a.hold_s, a.wait_s, a.hold_end, r.result_state
  FROM v_attributed a
  LEFT JOIN v_run_policy r ON CAST(r.run_id AS STRING) = a.unit_id
  WHERE a.workload = 'job' AND a.counted_hold_s > 0 AND a.hold_end IS NOT NULL
),
h AS (
  SELECT unit_id, COUNT(*) AS parts, MAX(end_time) AS last_end
  FROM v_job_holds
  GROUP BY 1
)
SELECT CASE WHEN j.wait_s = 0                            THEN '1. no wait'
            WHEN h.parts = 1 AND h.last_end = j.hold_end THEN '2. waits at its start only'
            WHEN h.parts IS NOT NULL                     THEN '3. loses its nodes after it had them'
            WHEN j.result_state = 'SUCCEEDED'            THEN '4. no time on a node, succeeded'
            ELSE                                              '5. no time on a node, not succeeded' END AS wait_shape,
       COUNT(*)                                          AS task_runs,
       ROUND(SUM(j.counted_hold_s * j.gpus) / 3600.0, 1) AS counted_gpu_hours,
       ROUND(SUM(j.wait_s * j.gpus) / 3600.0, 1)         AS wait_gpu_hours,
       ROUND(SUM(j.hold_s * j.gpus) / 3600.0, 1)         AS gpu_hours
FROM j
LEFT JOIN h USING (unit_id)
GROUP BY 1
ORDER BY 1

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A4d. Succeeded runs with no time on a node: what had the nodes
-- MAGIC One row for each run of row 4 in A4c, the largest first. The correction gave the nodes to other units for
-- MAGIC all the counted time of the run. This cell shows which units had them.
-- MAGIC
-- MAGIC The run:
-- MAGIC - `day`, `run_id`: the day when the counted time starts, and the ID of the task run. To see the run, set
-- MAGIC   `day` in the A4 chart cell.
-- MAGIC - `nodes`, `counted_hours`, `counted_gpu_hours`: the size of the run before the correction.
-- MAGIC
-- MAGIC The other columns are numbers of nodes, as an average over the counted time of the run:
-- MAGIC - `nb_nodes`: the nodes of the notebook holds. They count first.
-- MAGIC - `nb_idle_nodes`: the part of `nb_nodes` in the idle timeout, after the last activity of the hold. If the
-- MAGIC   session ended before the timeout, these nodes were free.
-- MAGIC - `older_job_nodes`: the nodes of the older runs that the correction keeps on their nodes.
-- MAGIC - `older_job_nodes_that_waited`: the part of `older_job_nodes` from runs that have a wait of their own. An
-- MAGIC   older run with no wait was probably on its nodes. An older run with a wait can get its nodes later than
-- MAGIC   the correction says. The scheduler does not take nodes from a younger run that has them.
-- MAGIC - `younger_job_nodes`: the nodes of the younger runs on their nodes. A smaller run can go first.
-- MAGIC - `free_nodes`: the reservation minus the nodes above.
-- MAGIC
-- MAGIC The run really had its nodes for a part of this time. So `nb_idle_nodes` or `older_job_nodes_that_waited`
-- MAGIC has nodes that were free for it.

-- COMMAND ----------

-- DBTITLE 1,A4d. Succeeded runs with no time on a node: what had the nodes
WITH z AS (
  -- the runs that succeeded and keep no time on a node: whole nodes, from the start of the counted time to its end
  SELECT a.unit_id,
         timestampadd(SECOND, -CAST(a.counted_hold_s AS INT), a.hold_end) AS start_time,
         a.hold_end                                                       AS end_time,
         CAST(CEIL(ROUND(a.gpus / p.nb_gpus, 6)) AS INT)                  AS nodes,
         a.gpus, a.counted_hold_s,
         CAST(p.reserved_gpus / p.nb_gpus AS INT)                         AS cap
  FROM v_attributed a
  CROSS JOIN v_params p
  JOIN v_run_policy r ON CAST(r.run_id AS STRING) = a.unit_id
  WHERE a.workload = 'job' AND a.counted_hold_s > 0 AND a.hold_s = 0 AND a.hold_end IS NOT NULL
    AND r.result_state = 'SUCCEEDED'
),
jh AS (
  -- each part of a job run on its nodes, with the nodes, the wait and the start of the counted time of the run
  SELECT h.unit_id, h.start_time, h.end_time, a.wait_s,
         CAST(CEIL(ROUND(a.gpus / p.nb_gpus, 6)) AS INT)                  AS nodes,
         timestampadd(SECOND, -CAST(a.counted_hold_s AS INT), a.hold_end) AS run_start
  FROM v_job_holds h
  JOIN v_attributed a ON a.workload = 'job' AND a.unit_id = h.unit_id
  CROSS JOIN v_params p
),
nb AS (
  -- each notebook hold: whole nodes, and the end of its last activity
  SELECT a.unit_id, MIN(a.start_time) AS start_time, MAX(a.hold_end) AS end_time,
         CEIL(ROUND(SUM(a.gpus / p.nb_gpus), 6)) AS nodes,
         MAX(s.activity_end)                     AS activity_end
  FROM v_attributed a
  CROSS JOIN v_params p
  LEFT JOIN (SELECT concat(session_id, '#', island) AS unit_id, MAX(activity_end) AS activity_end
             FROM v_nb_session_policy_resolved GROUP BY 1) s ON s.unit_id = a.unit_id
  WHERE a.workload = 'notebook' AND a.hold_s > 0 AND a.hold_end IS NOT NULL
  GROUP BY 1
),
oj AS (
  -- the node-seconds of the job runs in the counted time of each run of z. Older means: before it in the order of A4
  SELECT unit_id,
         SUM(IF(older, node_s, 0))                AS older_s,
         SUM(IF(older AND wait_s > 0, node_s, 0)) AS older_waited_s,
         SUM(IF(older, 0, node_s))                AS younger_s
  FROM (
    SELECT z.unit_id, jh.wait_s,
           jh.run_start < z.start_time OR (jh.run_start = z.start_time AND jh.unit_id < z.unit_id) AS older,
           jh.nodes * TIMESTAMPDIFF(SECOND, GREATEST(jh.start_time, z.start_time),
                                            LEAST(jh.end_time, z.end_time))                         AS node_s
    FROM z
    JOIN jh ON jh.start_time < z.end_time AND jh.end_time > z.start_time
  )
  GROUP BY 1
),
onb AS (
  -- the node-seconds of the notebook holds in that time, and the part after the last activity of the hold
  SELECT z.unit_id,
         SUM(nb.nodes * TIMESTAMPDIFF(SECOND, GREATEST(nb.start_time, z.start_time),
                                              LEAST(nb.end_time, z.end_time)))                     AS nb_s,
         SUM(nb.nodes * GREATEST(TIMESTAMPDIFF(SECOND,
                                               GREATEST(z.start_time, COALESCE(nb.activity_end, nb.end_time)),
                                               LEAST(nb.end_time, z.end_time)), 0))                AS nb_idle_s
  FROM z
  JOIN nb ON nb.start_time < z.end_time AND nb.end_time > z.start_time
  GROUP BY 1
)
SELECT to_date(z.start_time)                                      AS day,
       z.unit_id                                                  AS run_id,
       z.nodes,
       ROUND(z.counted_hold_s / 3600.0, 2)                        AS counted_hours,
       ROUND(z.counted_hold_s * z.gpus / 3600.0, 1)               AS counted_gpu_hours,
       ROUND(COALESCE(n.nb_s, 0) / z.counted_hold_s, 1)           AS nb_nodes,
       ROUND(COALESCE(n.nb_idle_s, 0) / z.counted_hold_s, 1)      AS nb_idle_nodes,
       ROUND(COALESCE(o.older_s, 0) / z.counted_hold_s, 1)        AS older_job_nodes,
       ROUND(COALESCE(o.older_waited_s, 0) / z.counted_hold_s, 1) AS older_job_nodes_that_waited,
       ROUND(COALESCE(o.younger_s, 0) / z.counted_hold_s, 1)      AS younger_job_nodes,
       ROUND(z.cap - (COALESCE(n.nb_s, 0) + COALESCE(o.older_s, 0) + COALESCE(o.younger_s, 0)) / z.counted_hold_s,
             1)                                                   AS free_nodes
FROM z
LEFT JOIN oj o USING (unit_id)
LEFT JOIN onb n USING (unit_id)
ORDER BY z.counted_hold_s * z.gpus DESC
LIMIT 20

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## A4. Policy tags
-- MAGIC Tags for each policy come from its own billing rows, which are non-reserved by definition, across all
-- MAGIC workspaces. custom_tags mixes policy, job and workspace tags (per a code reading, policy tags win on key
-- MAGIC conflicts with job tags). Only key=value pairs present on every row for the policy are kept, so job tags drop
-- MAGIC out unless the policy has a single job (`billing_jobs` = 1). A policy with no billing rows in the lookback
-- MAGIC gets no tags.

-- COMMAND ----------

-- DBTITLE 1,A4 · v_policy_rows
CREATE OR REPLACE TABLE v_policy_rows AS
SELECT
  u.usage_metadata.usage_policy_id AS policy_id,
  u.usage_metadata.job_id          AS job_id,
  u.workspace_id,
  u.custom_tags
FROM system.billing.usage u
CROSS JOIN v_params p
WHERE u.usage_metadata.usage_policy_id IN (SELECT DISTINCT policy_id FROM v_attributed)
  AND u.usage_date >= date_sub(current_date(), p.policy_lookback_days)

-- COMMAND ----------

-- DBTITLE 1,A4 · v_policy_tags
CREATE OR REPLACE TABLE v_policy_tags AS
WITH ev AS (
  SELECT policy_id,
         COUNT(*)                     AS billing_rows,
         COUNT(DISTINCT job_id)       AS billing_jobs,
         COUNT(DISTINCT workspace_id) AS billing_workspaces
  FROM v_policy_rows
  GROUP BY 1
),
kv AS (
  SELECT policy_id, key, value, COUNT(*) AS n
  FROM v_policy_rows
  LATERAL VIEW explode(custom_tags) e AS key, value
  GROUP BY 1, 2, 3
)
SELECT ev.*,
       map_from_entries(collect_list(IF(kv.n = ev.billing_rows, struct(kv.key, kv.value), NULL))) AS policy_tags
FROM ev
LEFT JOIN kv USING (policy_id)
GROUP BY ev.policy_id, ev.billing_rows, ev.billing_jobs, ev.billing_workspaces

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A4a. Tags per reserved policy
-- MAGIC NULL billing_rows = no billing rows in the lookback.

-- COMMAND ----------

-- DBTITLE 1,A4a. Tags per reserved policy
SELECT p.policy_id,
       t.billing_rows, t.billing_jobs, t.billing_workspaces,
       IF(t.policy_tags IS NULL, NULL, size(t.policy_tags)) AS n_tags,
       t.policy_tags
FROM (SELECT DISTINCT policy_id FROM v_attributed WHERE policy_id IS NOT NULL) p
LEFT JOIN v_policy_tags t USING (policy_id)
ORDER BY n_tags NULLS FIRST, p.policy_id

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## A5. DBUs per policy per month
-- MAGIC Month of run start / hold start. `dbus` = GPU-hold-hours x `dbus_per_gpu_hour`. Runs and holds with no policy
-- MAGIC are the NULL row. `runs_gpus_assumed` counts job runs only (every notebook hold uses `nb_gpus x share`).
-- MAGIC ### A5a. DBUs per policy per month
-- MAGIC The select below prints `v_policy_dbus` by month and policy.

-- COMMAND ----------

-- DBTITLE 1,A5 · v_policy_dbus
CREATE OR REPLACE TABLE v_policy_dbus AS
SELECT
  date_trunc('MONTH', a.start_time)                                         AS month,
  a.policy_id,
  COUNT(DISTINCT IF(a.workload = 'job', a.workload_key, NULL))              AS jobs,
  SUM(IF(a.workload = 'job', 1, 0))                                         AS task_runs,
  COUNT(DISTINCT IF(a.workload = 'notebook', a.workload_key, NULL))         AS notebooks,
  SUM(IF(a.workload = 'notebook', 1, 0))                                    AS nb_holds,
  SUM(IF(a.workload = 'job' AND a.gpus_assumed, 1, 0))                      AS runs_gpus_assumed,
  SUM(IF(a.hold_s IS NULL, 1, 0))                                           AS runs_no_hold,
  ROUND(SUM(IF(a.workload = 'job', a.hold_s * a.gpus, 0)) / 3600.0, 1)      AS job_gpu_hours,
  ROUND(SUM(IF(a.workload = 'notebook', a.hold_s * a.gpus, 0)) / 3600.0, 1) AS nb_gpu_hours,
  ROUND(SUM(a.hold_s * a.gpus) / 3600.0, 1)                                 AS gpu_hours,
  ROUND(SUM(a.hold_s * a.gpus) / 3600.0 * MAX(p.dbus_per_gpu_hour), 2)      AS dbus,
  any_value(t.policy_tags)                                                  AS policy_tags  -- one tags row per policy; maps can't be grouped on
FROM v_attributed a
CROSS JOIN v_params p
LEFT JOIN v_policy_tags t USING (policy_id)
GROUP BY 1, 2

-- COMMAND ----------

-- DBTITLE 1,A5a. DBUs per policy per month
SELECT month, policy_id, jobs, task_runs, notebooks, nb_holds, runs_gpus_assumed, runs_no_hold,
       job_gpu_hours, nb_gpu_hours, gpu_hours, dbus, policy_tags
FROM v_policy_dbus
ORDER BY month DESC, dbus DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A5a chart. GPU-hours per policy per month
-- MAGIC One row for each month and policy, by the start of the run or the hold. A policy has the name of its use
-- MAGIC cases when N4 found them.
-- MAGIC
-- MAGIC `█` is the job GPU-hours and `▓` is the notebook GPU-hours. The longest bar is 40 characters.
-- MAGIC `percent_of_reservation` is the GPU-hours as a part of the reservation of the month. The DBUs are these
-- MAGIC GPU-hours multiplied by `dbus_per_gpu_hour`, so the shape is the same.

-- COMMAND ----------

-- DBTITLE 1,A5a chart. GPU-hours per policy per month
WITH k AS (
  -- a policy has the name of its use cases when N4 found them
  SELECT d.month,
         CASE WHEN d.policy_id IS NULL THEN '(no policy)'
              WHEN u.use_cases IS NULL THEN d.policy_id
              ELSE concat(u.use_cases, ' (', d.policy_id, ')') END AS policy,
         d.job_gpu_hours, d.nb_gpu_hours
  FROM v_policy_dbus d
  LEFT JOIN (SELECT policy_id, concat_ws(' / ', sort_array(collect_set(use_case_name))) AS use_cases
             FROM v_policy_use_cases GROUP BY 1) u USING (policy_id)
),
res AS (
  -- the reservation of each month: reserved_gpus for every hour of the month between since and until
  SELECT m.month,
         NULLIF(p.reserved_gpus / 3600.0
                * GREATEST(unix_timestamp(LEAST(p.until, m.month + INTERVAL 1 MONTH))
                           - unix_timestamp(GREATEST(p.since, m.month)), 0), 0) AS reservation_gpu_hours
  FROM (SELECT DISTINCT month FROM k) m
  CROSS JOIN v_params p
)
SELECT to_date(k.month)                                                                     AS month,
       k.policy,
       ROUND(k.job_gpu_hours + k.nb_gpu_hours, 1)                                           AS gpu_hours,
       ROUND(100 * (k.job_gpu_hours + k.nb_gpu_hours) / r.reservation_gpu_hours, 1)         AS percent_of_reservation,
       concat(repeat('█', CAST(ROUND(k.job_gpu_hours / s.per_char) AS INT)),
              repeat('▓', CAST(ROUND((k.job_gpu_hours + k.nb_gpu_hours) / s.per_char) AS INT)
                          - CAST(ROUND(k.job_gpu_hours / s.per_char) AS INT)))               AS `GPU-hours`
FROM k
JOIN res r USING (month)
CROSS JOIN (SELECT NULLIF(MAX(job_gpu_hours + nb_gpu_hours), 0) / 40.0 AS per_char FROM k) s   -- the longest bar: 40
ORDER BY k.month DESC, gpu_hours DESC, k.policy

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## A6. GPU-hours and DBUs per team per month
-- MAGIC A5 by team instead of policy. `team_basis` says how the team was decided (A4); a NULL team is a unit whose
-- MAGIC policy and user don't pin one team down.

-- COMMAND ----------

-- DBTITLE 1,A6. GPU-hours and DBUs per team per month
SELECT date_trunc('MONTH', a.start_time)                                         AS month,
       a.team,
       a.team_basis,
       SUM(IF(a.workload = 'job', 1, 0))                                         AS task_runs,
       SUM(IF(a.workload = 'notebook', 1, 0))                                    AS nb_holds,
       COUNT(DISTINCT a.identity)                                                AS identities,
       ROUND(SUM(IF(a.workload = 'job', a.hold_s * a.gpus, 0)) / 3600.0, 1)      AS job_gpu_hours,
       ROUND(SUM(IF(a.workload = 'notebook', a.hold_s * a.gpus, 0)) / 3600.0, 1) AS nb_gpu_hours,
       ROUND(SUM(a.hold_s * a.gpus) / 3600.0, 1)                                 AS gpu_hours,
       ROUND(SUM(a.hold_s * a.gpus) / 3600.0 * MAX(p.dbus_per_gpu_hour), 2)      AS dbus
FROM v_attributed a
CROSS JOIN v_params p
GROUP BY 1, 2, 3
ORDER BY month DESC, gpu_hours DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A6 chart. GPU-hours per team per month
-- MAGIC The same chart as A5a, by team. '(no team)' has the units whose policy and user do not give one team.

-- COMMAND ----------

-- DBTITLE 1,A6 chart. GPU-hours per team per month
WITH k AS (
  SELECT date_trunc('MONTH', start_time)                           AS month,
         COALESCE(team, '(no team)')                               AS team,
         SUM(IF(workload = 'job', hold_s * gpus, 0)) / 3600.0      AS job_gpu_hours,
         SUM(IF(workload = 'notebook', hold_s * gpus, 0)) / 3600.0 AS nb_gpu_hours
  FROM v_attributed
  WHERE hold_s IS NOT NULL
  GROUP BY 1, 2
),
res AS (
  -- the reservation of each month: reserved_gpus for every hour of the month between since and until
  SELECT m.month,
         NULLIF(p.reserved_gpus / 3600.0
                * GREATEST(unix_timestamp(LEAST(p.until, m.month + INTERVAL 1 MONTH))
                           - unix_timestamp(GREATEST(p.since, m.month)), 0), 0) AS reservation_gpu_hours
  FROM (SELECT DISTINCT month FROM k) m
  CROSS JOIN v_params p
)
SELECT to_date(k.month)                                                                     AS month,
       k.team,
       ROUND(k.job_gpu_hours + k.nb_gpu_hours, 1)                                           AS gpu_hours,
       ROUND(100 * (k.job_gpu_hours + k.nb_gpu_hours) / r.reservation_gpu_hours, 1)         AS percent_of_reservation,
       concat(repeat('█', CAST(ROUND(k.job_gpu_hours / s.per_char) AS INT)),
              repeat('▓', CAST(ROUND((k.job_gpu_hours + k.nb_gpu_hours) / s.per_char) AS INT)
                          - CAST(ROUND(k.job_gpu_hours / s.per_char) AS INT)))               AS `GPU-hours`
FROM k
JOIN res r USING (month)
CROSS JOIN (SELECT NULLIF(MAX(job_gpu_hours + nb_gpu_hours), 0) / 40.0 AS per_char FROM k) s   -- the longest bar: 40
ORDER BY k.month DESC, gpu_hours DESC, k.team

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## A7. Peak concurrent nodes per day
-- MAGIC How many reserved nodes were held at the same time: for the whole pool, and per use case, user and team. This
-- MAGIC needs each unit's start and end, not just its hours, so `v_unit_intervals` gives every `v_attributed` row an
-- MAGIC interval:
-- MAGIC - Job runs: the time on the nodes from A4 · v_job_holds. A run that waited in the middle of its time has
-- MAGIC   more than one row. Runs with no `hold_s` yet are left out.
-- MAGIC - Notebook holds: `hold_start` to `hold_end` (N1).
-- MAGIC - `nodes` = `gpus` / `nb_gpus` (GPUs per node). A notebook row's `nodes` is its share of the hold.
-- MAGIC
-- MAGIC `use_case`, in order (the same rule as `team` in A4):
-- MAGIC - 'policy use case': the unit's policy maps to exactly one use case (N4 · v_policy_use_cases).
-- MAGIC - 'only use case of user': the identity is in exactly one use case that a policy's tags carry. Use cases that
-- MAGIC   matched no policy are ignored, as in N4; an identity with none that match falls back to its only sheet use case.
-- MAGIC - 'user in several use cases' / 'user not in sheet' / 'no identity': no use case (NULL).

-- COMMAND ----------

-- DBTITLE 1,A7 · v_unit_intervals
CREATE OR REPLACE TABLE v_unit_intervals AS
WITH puc AS (
  SELECT policy_id, MIN(use_case_name) AS use_case, COUNT(DISTINCT use_case_name) AS use_cases
  FROM v_policy_use_cases GROUP BY 1
),
uuc AS (
  -- the identity's use cases that a policy carries; if none do, all of its sheet use cases
  SELECT identity_key,
         COALESCE(MIN(IF(tagged, use_case_name, NULL)), MIN(use_case_name))                         AS use_case,
         COALESCE(NULLIF(COUNT(DISTINCT IF(tagged, use_case_name, NULL)), 0), COUNT(DISTINCT use_case_name)) AS use_cases
  FROM (
    SELECT t.identity_key, t.use_case_name,
           t.use_case_name IN (SELECT use_case_name FROM v_policy_use_cases) AS tagged
    FROM v_user_teams t
  )
  GROUP BY 1
),
t AS (
  -- a job run has one row for each part of its time on its nodes (A4 · v_job_holds); a notebook row has its hold
  SELECT a.workload, a.unit_id, a.identity, a.policy_id, a.team, a.team_basis, a.hold_s,
         IF(a.workload = 'job', h.start_time, a.start_time) AS start_time,
         IF(a.workload = 'job', h.end_time, a.hold_end)     AS end_time,
         a.gpus / p.nb_gpus                                 AS nodes
  FROM v_attributed a
  CROSS JOIN v_params p
  LEFT JOIN v_job_holds h ON a.workload = 'job' AND h.unit_id = a.unit_id
)
SELECT t.workload, t.unit_id, t.identity, t.policy_id, t.team, t.team_basis,
       CASE WHEN puc.use_cases = 1 THEN puc.use_case
            WHEN uuc.use_cases = 1 THEN uuc.use_case END                  AS use_case,
       CASE WHEN puc.use_cases = 1     THEN 'policy use case'
            WHEN uuc.use_cases = 1     THEN 'only use case of user'
            WHEN uuc.use_cases > 1     THEN 'user in several use cases'
            WHEN t.identity IS NULL    THEN 'no identity'
            ELSE                            'user not in sheet' END       AS use_case_basis,
       t.start_time,
       t.end_time,
       t.nodes
FROM t
LEFT JOIN puc ON puc.policy_id = t.policy_id
LEFT JOIN uuc ON uuc.identity_key = lower(trim(t.identity))
WHERE t.hold_s > 0 AND t.end_time IS NOT NULL

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A7a. Node-hours by how the use case was decided
-- MAGIC How much of the held time has a use case at all. The NULL rows show up as '(unknown)' in A7c.

-- COMMAND ----------

-- DBTITLE 1,A7a. Node-hours by how the use case was decided
SELECT use_case_basis,
       COUNT(DISTINCT identity)                                                             AS identities,
       COUNT(DISTINCT use_case)                                                             AS use_cases,
       ROUND(SUM(IF(workload = 'job', nodes * TIMESTAMPDIFF(SECOND, start_time, end_time), 0)) / 3600.0, 1)      AS job_node_hours,
       ROUND(SUM(IF(workload = 'notebook', nodes * TIMESTAMPDIFF(SECOND, start_time, end_time), 0)) / 3600.0, 1) AS nb_node_hours,
       ROUND(SUM(nodes * TIMESTAMPDIFF(SECOND, start_time, end_time)) / 3600.0, 1)          AS node_hours
FROM v_unit_intervals
GROUP BY 1
ORDER BY node_hours DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A7 · v_daily_peaks
-- MAGIC `v_daily_peaks`: one row per (`dim`, `key`, `day`) with `peak_nodes`, the most nodes held at one moment that
-- MAGIC day, and `peak_at`, a moment it was reached. `dim` is 'pool' (key 'all'), 'workload' ('job' / 'notebook'),
-- MAGIC 'use_case', 'identity' or 'team'; a NULL key is '(unknown)'.
-- MAGIC - Nodes are whole: a notebook hold shared by several users counts as one node for each use case, user or team
-- MAGIC   in it, and once for the pool. So per-key peaks can add up to more than the pool's peak; they would anyway,
-- MAGIC   since each key peaks at its own time.
-- MAGIC - A unit still held at midnight carries into the next day.
-- MAGIC - Days are in the session time zone, from `since` to `until`. The last day or two run low: N2 leaves out
-- MAGIC   notebook holds from the last 24 hours, and audit and timeline rows arrive late.

-- COMMAND ----------

-- DBTITLE 1,A7 · v_daily_peaks
CREATE OR REPLACE TABLE v_daily_peaks AS
WITH dims AS (
  SELECT d.dim, d.key, u.unit_id, u.start_time, u.end_time, u.nodes
  FROM v_unit_intervals u
  LATERAL VIEW stack(5, 'pool',     'all',
                        'workload', u.workload,
                        'use_case', COALESCE(u.use_case, '(unknown)'),
                        'identity', COALESCE(lower(trim(u.identity)), '(unknown)'),
                        'team',     COALESCE(u.team, '(unknown)')) d AS dim, key
),
iv AS (
  -- one interval per unit and part within a key: a shared notebook hold's shares add up to at most one node
  SELECT dim, key, unit_id, start_time, end_time,
         CEIL(ROUND(SUM(nodes), 6)) AS nodes
  FROM dims
  GROUP BY 1, 2, 3, 4, 5
),
days AS (
  SELECT explode(sequence(to_date(since), to_date(until), INTERVAL 1 DAY)) AS day FROM v_params
),
ev AS (
  SELECT dim, key, start_time AS t, nodes AS d FROM iv
  UNION ALL
  SELECT dim, key, end_time, -nodes FROM iv
  UNION ALL
  -- a zero marker at each midnight, so a day with no start or end still reports what it carried in
  SELECT k.dim, k.key, CAST(d.day AS TIMESTAMP), 0
  FROM (SELECT DISTINCT dim, key FROM iv) k
  CROSS JOIN days d
),
run AS (
  -- at the same instant: releases, then the midnight marker, then acquisitions
  SELECT dim, key, t,
         SUM(d) OVER (PARTITION BY dim, key ORDER BY t, d ROWS UNBOUNDED PRECEDING) AS nodes_held
  FROM ev
)
SELECT r.dim, r.key, to_date(r.t) AS day,
       CAST(MAX(r.nodes_held) AS INT)  AS peak_nodes,
       max_by(r.t, r.nodes_held)       AS peak_at
FROM run r
JOIN days d ON d.day = to_date(r.t)
GROUP BY 1, 2, 3

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A7 chart 1. The count of nodes through one day
-- MAGIC ![Example: the units of one day, and the peak of the day](./figures/a7_day_peak.png)
-- MAGIC
-- MAGIC The figure shows example data. The two cells below draw the same from the tables of this workspace. Chart 1
-- MAGIC is the upper plot of the figure, with the time from top to bottom. Chart 2 is the lower plot.
-- MAGIC
-- MAGIC Chart 1 shows one day of `v_unit_intervals`, and the peak that `v_daily_peaks` has for it. It picks the day
-- MAGIC with the highest pool peak. To draw a different day, put it in `cfg` at the top of the cell.
-- MAGIC
-- MAGIC One row for each hour of the day. The row shows the moment in that hour with the most nodes (`at`). In the
-- MAGIC bar, one character is one node: `█` is a node of a job run, `▓` is a node of a notebook hold, and `░` is a
-- MAGIC free node. The column `peak` marks the hour of the peak of the day. No row has more nodes than that row.

-- COMMAND ----------

-- DBTITLE 1,A7 chart 1. The count of nodes through one day
WITH cfg AS (
  SELECT CAST(NULL AS DATE) AS day   -- to draw one day, put it here in place of NULL, such as DATE '2026-11-14'
),
d AS (
  -- the day of cfg. If cfg has no day: the day with the highest pool peak.
  SELECT k.day, k.peak_nodes, k.peak_at, CAST(p.reserved_gpus / p.nb_gpus AS INT) AS cap
  FROM v_daily_peaks k
  CROSS JOIN cfg c
  CROSS JOIN v_params p
  WHERE k.dim = 'pool' AND (c.day IS NULL OR k.day = c.day)
  ORDER BY k.peak_nodes DESC, k.day DESC
  LIMIT 1
),
iv AS (
  -- whole nodes for each unit, as A7 · v_daily_peaks counts them for the pool
  SELECT workload, unit_id, start_time, end_time, CAST(CEIL(ROUND(SUM(nodes), 6)) AS INT) AS nodes
  FROM v_unit_intervals
  GROUP BY 1, 2, 3, 4
),
steps AS (
  -- the two counts after every change, and the time of the next change
  SELECT t, LEAD(t) OVER (ORDER BY t)                 AS next_t,
         CAST(SUM(SUM(d_job)) OVER (ORDER BY t) AS INT) AS job_nodes,
         CAST(SUM(SUM(d_nb)) OVER (ORDER BY t) AS INT)  AS nb_nodes
  FROM (
    SELECT start_time AS t, IF(workload = 'job', nodes, 0) AS d_job, IF(workload = 'notebook', nodes, 0) AS d_nb FROM iv
    UNION ALL
    SELECT end_time, IF(workload = 'job', -nodes, 0), IF(workload = 'notebook', -nodes, 0) FROM iv
  )
  GROUP BY t
),
hours AS (
  SELECT x.i,
         timestampadd(HOUR, x.i, CAST(d.day AS TIMESTAMP))     AS hour_start,
         timestampadd(HOUR, x.i + 1, CAST(d.day AS TIMESTAMP)) AS hour_end
  FROM d
  CROSS JOIN (SELECT explode(sequence(0, 23)) AS i) x
),
most AS (
  -- in each hour, the moment with the most nodes
  SELECT h.i, GREATEST(s.t, h.hour_start) AS at, s.job_nodes, s.nb_nodes,
         ROW_NUMBER() OVER (PARTITION BY h.i ORDER BY s.job_nodes + s.nb_nodes DESC, s.t) AS rn
  FROM hours h
  JOIN steps s ON s.t < h.hour_end AND s.next_t > h.hour_start
)
SELECT d.day,
       date_format(h.hour_start, 'HH:mm')                           AS hour,
       date_format(w.at, 'HH:mm')                                   AS at,
       COALESCE(w.job_nodes, 0)                                     AS job_nodes,
       COALESCE(w.nb_nodes, 0)                                      AS notebook_nodes,
       COALESCE(w.job_nodes + w.nb_nodes, 0)                        AS nodes,
       d.cap                                                        AS reserved_nodes,
       concat(repeat('█', COALESCE(w.job_nodes, 0)),
              repeat('▓', COALESCE(w.nb_nodes, 0)),
              repeat('░', d.cap - COALESCE(w.job_nodes + w.nb_nodes, 0))) AS `nodes (one character each)`,
       IF(d.peak_at >= h.hour_start AND d.peak_at < h.hour_end,
          concat('the peak of the day: ', d.peak_nodes, ' nodes at ', date_format(d.peak_at, 'HH:mm')), '') AS peak
FROM hours h
CROSS JOIN d
LEFT JOIN most w ON w.i = h.i AND w.rn = 1
ORDER BY h.i

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A7 chart 2. The units of that day
-- MAGIC One row for each unit that holds a node on the same day, in the order of the start. A unit is a job run or a
-- MAGIC notebook hold. To draw a different day, put it in `cfg`, the same as in chart 1.
-- MAGIC
-- MAGIC One character is 30 minutes. The character is `█` for a job run and `▓` for a notebook hold. A half hour has
-- MAGIC that character if the unit holds its nodes at some time in it. A job run that waited in the middle of its
-- MAGIC time has a gap.
-- MAGIC
-- MAGIC The count of chart 1 at a moment is the sum of `nodes` of the rows that hold nodes at that moment. The figure
-- MAGIC puts a unit on one lane for each of its nodes. This chart has one row for each unit.

-- COMMAND ----------

-- DBTITLE 1,A7 chart 2. The units of that day
WITH cfg AS (
  SELECT CAST(NULL AS DATE) AS day   -- to draw one day, put it here in place of NULL, such as DATE '2026-11-14'
),
d AS (
  -- the day of cfg. If cfg has no day: the day with the highest pool peak.
  SELECT CAST(k.day AS TIMESTAMP) AS day_start, timestampadd(DAY, 1, CAST(k.day AS TIMESTAMP)) AS day_end
  FROM v_daily_peaks k
  CROSS JOIN cfg c
  WHERE k.dim = 'pool' AND (c.day IS NULL OR k.day = c.day)
  ORDER BY k.peak_nodes DESC, k.day DESC
  LIMIT 1
),
parts AS (
  -- the rows of v_unit_intervals that have time in that day
  SELECT u.*
  FROM v_unit_intervals u
  CROSS JOIN d
  WHERE u.start_time < d.day_end AND u.end_time > d.day_start
),
units AS (
  -- one row for each unit: a job run, or a notebook hold with all its notebooks and users
  SELECT workload, unit_id,
         concat_ws(' / ', sort_array(collect_set(identity))) AS identity,
         concat_ws(' / ', sort_array(collect_set(team)))     AS team,
         concat_ws(' / ', sort_array(collect_set(use_case))) AS use_case,
         MIN(start_time) AS start_time, MAX(end_time) AS end_time
  FROM parts
  GROUP BY 1, 2
),
whole AS (
  -- whole nodes for each unit, as A7 · v_daily_peaks counts them for the pool
  SELECT unit_id, MAX(nodes) AS nodes
  FROM (
    SELECT unit_id, start_time, end_time, CAST(CEIL(ROUND(SUM(nodes), 6)) AS INT) AS nodes FROM parts GROUP BY 1, 2, 3
  )
  GROUP BY 1
),
slots AS (
  -- the 48 half hours of the day
  SELECT x.i,
         timestampadd(MINUTE, 30 * x.i, d.day_start)       AS slot_start,
         timestampadd(MINUTE, 30 * (x.i + 1), d.day_start) AS slot_end
  FROM d
  CROSS JOIN (SELECT explode(sequence(0, 47)) AS i) x
),
drawn AS (
  -- a character is drawn for a half hour if the unit holds its nodes at some time in it: █ a job run, ▓ a notebook hold
  SELECT u.unit_id,
         array_join(transform(array_sort(collect_list(struct(s.i, CASE WHEN n.hits = 0         THEN '░'
                                                                        WHEN u.workload = 'job' THEN '█'
                                                                        ELSE '▓' END AS c))), x -> x.c), '') AS t
  FROM units u
  CROSS JOIN slots s
  JOIN (
    SELECT u.unit_id, s.i, COUNT(p.unit_id) AS hits
    FROM units u
    CROSS JOIN slots s
    LEFT JOIN parts p ON p.unit_id = u.unit_id AND p.start_time < s.slot_end AND p.end_time > s.slot_start
    GROUP BY 1, 2
  ) n ON n.unit_id = u.unit_id AND n.i = s.i
  GROUP BY 1
)
SELECT to_date(d.day_start)                     AS day,
       u.workload, u.unit_id, w.nodes,
       substr(t.t, 1, 12)                       AS `00:00 to 06:00`,
       substr(t.t, 13, 12)                      AS `06:00 to 12:00`,
       substr(t.t, 25, 12)                      AS `12:00 to 18:00`,
       substr(t.t, 37, 12)                      AS `18:00 to 24:00`,
       date_format(u.start_time, 'MM-dd HH:mm') AS held_from,
       date_format(u.end_time, 'MM-dd HH:mm')   AS held_to,
       u.identity, u.team, u.use_case
FROM units u
CROSS JOIN d
JOIN whole w USING (unit_id)
JOIN drawn t USING (unit_id)
ORDER BY u.start_time, u.unit_id
LIMIT 200

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A7b. Pool: peak nodes per day
-- MAGIC `peak_nodes` of `reserved_nodes` (= `reserved_gpus` / `nb_gpus`). `peak_job_nodes` and `peak_nb_nodes` are each
-- MAGIC workload's own peak, not its part of the pool's peak. `over_cap` must be false on every day, because
-- MAGIC A4 · v_job_holds keeps the count at or below the reservation. A true row means that the notebook holds alone
-- MAGIC count more nodes than the reservation has.

-- COMMAND ----------

-- DBTITLE 1,A7b. Pool: peak nodes per day
SELECT d.day,
       d.peak_nodes,
       CAST(p.reserved_gpus / p.nb_gpus AS INT)        AS reserved_nodes,
       d.peak_at,
       COALESCE(j.peak_nodes, 0)                       AS peak_job_nodes,
       COALESCE(n.peak_nodes, 0)                       AS peak_nb_nodes,
       d.peak_nodes > p.reserved_gpus / p.nb_gpus      AS over_cap
FROM v_daily_peaks d
CROSS JOIN v_params p
LEFT JOIN v_daily_peaks j ON j.dim = 'workload' AND j.key = 'job'      AND j.day = d.day
LEFT JOIN v_daily_peaks n ON n.dim = 'workload' AND n.key = 'notebook' AND n.day = d.day
WHERE d.dim = 'pool'
ORDER BY d.day DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A7b chart. Pool: peak nodes per day
-- MAGIC One row for each day. One character is one node, and `░` is the rest of the reservation.
-- MAGIC - `pool` is `peak_nodes`: the most nodes that jobs and notebooks held together at one moment of the day. A `▒`
-- MAGIC   at the end of the bar is a count above the reservation. It must not be there.
-- MAGIC - `jobs alone` and `notebooks alone` are the peak of each workload alone. Those two peaks can be at different
-- MAGIC   moments of the day, so they do not add up to `pool`.

-- COMMAND ----------

-- DBTITLE 1,A7b chart. Pool: peak nodes per day
SELECT d.day,
       d.peak_nodes,
       concat(repeat('█', LEAST(d.peak_nodes, c.cap)),
              repeat('░', c.cap - d.peak_nodes),
              repeat('▒', d.peak_nodes - c.cap))                 AS `pool (one character for each node)`,
       COALESCE(j.peak_nodes, 0)                                 AS peak_job_nodes,
       concat(repeat('█', COALESCE(j.peak_nodes, 0)),
              repeat('░', c.cap - COALESCE(j.peak_nodes, 0)))    AS `jobs alone`,
       COALESCE(n.peak_nodes, 0)                                 AS peak_nb_nodes,
       concat(repeat('▓', COALESCE(n.peak_nodes, 0)),
              repeat('░', c.cap - COALESCE(n.peak_nodes, 0)))    AS `notebooks alone`
FROM v_daily_peaks d
CROSS JOIN (SELECT CAST(reserved_gpus / nb_gpus AS INT) AS cap FROM v_params) c
LEFT JOIN v_daily_peaks j ON j.dim = 'workload' AND j.key = 'job'      AND j.day = d.day
LEFT JOIN v_daily_peaks n ON n.dim = 'workload' AND n.key = 'notebook' AND n.day = d.day
WHERE d.dim = 'pool'
ORDER BY d.day DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A7c. Use case: peak nodes per day
-- MAGIC Days a use case held nothing are left out. '(unknown)' is every unit with no use case (A7a).

-- COMMAND ----------

-- DBTITLE 1,A7c. Use case: peak nodes per day
SELECT day, key AS use_case, peak_nodes, peak_at
FROM v_daily_peaks
WHERE dim = 'use_case' AND peak_nodes > 0
ORDER BY day DESC, peak_nodes DESC, use_case

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A7c chart. Use case: peak nodes per day
-- MAGIC One row for each month and use case. The bar has one character for each day of the month, with day 1 at the
-- MAGIC left. In this chart, a darker character is a higher peak. The character gives the peak of the day as a part
-- MAGIC of `highest_peak`, the highest peak of the use case in that month:
-- MAGIC - `░`: no node.
-- MAGIC - `▒`: a third or less.
-- MAGIC - `▓`: two thirds or less.
-- MAGIC - `█`: more than two thirds.
-- MAGIC
-- MAGIC The table above has the value of each day.

-- COMMAND ----------

-- DBTITLE 1,A7c chart. Use case: peak nodes per day
WITH m AS (
  -- one row for each use case and month, with the peak of each day of the month
  SELECT key, date_trunc('MONTH', day) AS month,
         MAX(peak_nodes)                                               AS highest_peak,
         SUM(IF(peak_nodes > 0, 1, 0))                                 AS days_with_nodes,
         map_from_entries(collect_list(struct(day(day), peak_nodes)))  AS peak_of_day
  FROM v_daily_peaks
  WHERE dim = 'use_case'
  GROUP BY 1, 2
)
SELECT to_date(m.month) AS month, m.key AS use_case, m.highest_peak, m.days_with_nodes,
       -- one character for each day of the month, by the peak of the day as a part of highest_peak:
       -- ░ no node, ▒ a third or less, ▓ two thirds or less, █ more than two thirds
       array_join(transform(sequence(1, day(last_day(to_date(m.month)))),
                            n -> CASE WHEN COALESCE(try_element_at(m.peak_of_day, n), 0) = 0          THEN '░'
                                      WHEN try_element_at(m.peak_of_day, n) * 3 <= m.highest_peak     THEN '▒'
                                      WHEN try_element_at(m.peak_of_day, n) * 3 <= m.highest_peak * 2 THEN '▓'
                                      ELSE '█' END), '') AS `day 1 to the last day of the month`
FROM m
WHERE m.highest_peak > 0
ORDER BY m.month DESC, m.highest_peak DESC, m.days_with_nodes DESC, m.key

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A7d. User: peak nodes per day
-- MAGIC `identity` is the job's run-as or the notebook's user (A4), lowercased so one person's jobs and notebooks add up.

-- COMMAND ----------

-- DBTITLE 1,A7d. User: peak nodes per day
SELECT day, key AS identity, peak_nodes, peak_at
FROM v_daily_peaks
WHERE dim = 'identity' AND peak_nodes > 0
ORDER BY day DESC, peak_nodes DESC, identity

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A7d chart. User: peak nodes per day
-- MAGIC The same chart as A7c, by user.

-- COMMAND ----------

-- DBTITLE 1,A7d chart. User: peak nodes per day
WITH m AS (
  -- one row for each user and month, with the peak of each day of the month
  SELECT key, date_trunc('MONTH', day) AS month,
         MAX(peak_nodes)                                               AS highest_peak,
         SUM(IF(peak_nodes > 0, 1, 0))                                 AS days_with_nodes,
         map_from_entries(collect_list(struct(day(day), peak_nodes)))  AS peak_of_day
  FROM v_daily_peaks
  WHERE dim = 'identity'
  GROUP BY 1, 2
)
SELECT to_date(m.month) AS month, m.key AS identity, m.highest_peak, m.days_with_nodes,
       -- one character for each day of the month, by the peak of the day as a part of highest_peak:
       -- ░ no node, ▒ a third or less, ▓ two thirds or less, █ more than two thirds
       array_join(transform(sequence(1, day(last_day(to_date(m.month)))),
                            n -> CASE WHEN COALESCE(try_element_at(m.peak_of_day, n), 0) = 0          THEN '░'
                                      WHEN try_element_at(m.peak_of_day, n) * 3 <= m.highest_peak     THEN '▒'
                                      WHEN try_element_at(m.peak_of_day, n) * 3 <= m.highest_peak * 2 THEN '▓'
                                      ELSE '█' END), '') AS `day 1 to the last day of the month`
FROM m
WHERE m.highest_peak > 0
ORDER BY m.month DESC, m.highest_peak DESC, m.days_with_nodes DESC, m.key

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A7e. Team: peak nodes per day

-- COMMAND ----------

-- DBTITLE 1,A7e. Team: peak nodes per day
SELECT day, key AS team, peak_nodes, peak_at
FROM v_daily_peaks
WHERE dim = 'team' AND peak_nodes > 0
ORDER BY day DESC, peak_nodes DESC, team

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A7e chart. Team: peak nodes per day
-- MAGIC The same chart as A7c, by team.

-- COMMAND ----------

-- DBTITLE 1,A7e chart. Team: peak nodes per day
WITH m AS (
  -- one row for each team and month, with the peak of each day of the month
  SELECT key, date_trunc('MONTH', day) AS month,
         MAX(peak_nodes)                                               AS highest_peak,
         SUM(IF(peak_nodes > 0, 1, 0))                                 AS days_with_nodes,
         map_from_entries(collect_list(struct(day(day), peak_nodes)))  AS peak_of_day
  FROM v_daily_peaks
  WHERE dim = 'team'
  GROUP BY 1, 2
)
SELECT to_date(m.month) AS month, m.key AS team, m.highest_peak, m.days_with_nodes,
       -- one character for each day of the month, by the peak of the day as a part of highest_peak:
       -- ░ no node, ▒ a third or less, ▓ two thirds or less, █ more than two thirds
       array_join(transform(sequence(1, day(last_day(to_date(m.month)))),
                            n -> CASE WHEN COALESCE(try_element_at(m.peak_of_day, n), 0) = 0          THEN '░'
                                      WHEN try_element_at(m.peak_of_day, n) * 3 <= m.highest_peak     THEN '▒'
                                      WHEN try_element_at(m.peak_of_day, n) * 3 <= m.highest_peak * 2 THEN '▓'
                                      ELSE '█' END), '') AS `day 1 to the last day of the month`
FROM m
WHERE m.highest_peak > 0
ORDER BY m.month DESC, m.highest_peak DESC, m.days_with_nodes DESC, m.key

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A7f. GPU-hours per use case per month
-- MAGIC A6 by use case instead of team: reserved GPU-hours for jobs and notebooks, by month of the hold's start.
-- MAGIC `use_case_basis` says how the use case was decided (A7 · v_unit_intervals); a NULL use case is a unit whose
-- MAGIC policy and user don't pin one use case down. `nb_gpu_hours` is the notebook column.

-- COMMAND ----------

-- DBTITLE 1,A7f. GPU-hours per use case per month
SELECT date_trunc('MONTH', u.start_time)                                                AS month,
       u.use_case,
       u.use_case_basis,
       COUNT(DISTINCT lower(trim(u.identity)))                                          AS identities,
       ROUND(SUM(IF(u.workload = 'job', u.nodes * p.nb_gpus * TIMESTAMPDIFF(SECOND, u.start_time, u.end_time), 0)) / 3600.0, 1)      AS job_gpu_hours,
       ROUND(SUM(IF(u.workload = 'notebook', u.nodes * p.nb_gpus * TIMESTAMPDIFF(SECOND, u.start_time, u.end_time), 0)) / 3600.0, 1) AS nb_gpu_hours,
       ROUND(SUM(u.nodes * p.nb_gpus * TIMESTAMPDIFF(SECOND, u.start_time, u.end_time)) / 3600.0, 1)                                 AS gpu_hours
FROM v_unit_intervals u
CROSS JOIN v_params p
GROUP BY 1, 2, 3
ORDER BY month DESC, gpu_hours DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A7f chart. GPU-hours per use case per month
-- MAGIC The same chart as A5a, by use case. '(no use case)' has the units whose policy and user do not give one use
-- MAGIC case.

-- COMMAND ----------

-- DBTITLE 1,A7f chart. GPU-hours per use case per month
WITH k AS (
  SELECT date_trunc('MONTH', u.start_time)   AS month,
         COALESCE(u.use_case, '(no use case)') AS use_case,
         SUM(IF(u.workload = 'job', u.nodes * p.nb_gpus * TIMESTAMPDIFF(SECOND, u.start_time, u.end_time), 0))
           / 3600.0                            AS job_gpu_hours,
         SUM(IF(u.workload = 'notebook', u.nodes * p.nb_gpus * TIMESTAMPDIFF(SECOND, u.start_time, u.end_time), 0))
           / 3600.0                            AS nb_gpu_hours
  FROM v_unit_intervals u
  CROSS JOIN v_params p
  GROUP BY 1, 2
),
res AS (
  -- the reservation of each month: reserved_gpus for every hour of the month between since and until
  SELECT m.month,
         NULLIF(p.reserved_gpus / 3600.0
                * GREATEST(unix_timestamp(LEAST(p.until, m.month + INTERVAL 1 MONTH))
                           - unix_timestamp(GREATEST(p.since, m.month)), 0), 0) AS reservation_gpu_hours
  FROM (SELECT DISTINCT month FROM k) m
  CROSS JOIN v_params p
)
SELECT to_date(k.month)                                                                     AS month,
       k.use_case,
       ROUND(k.job_gpu_hours + k.nb_gpu_hours, 1)                                           AS gpu_hours,
       ROUND(100 * (k.job_gpu_hours + k.nb_gpu_hours) / r.reservation_gpu_hours, 1)         AS percent_of_reservation,
       concat(repeat('█', CAST(ROUND(k.job_gpu_hours / s.per_char) AS INT)),
              repeat('▓', CAST(ROUND((k.job_gpu_hours + k.nb_gpu_hours) / s.per_char) AS INT)
                          - CAST(ROUND(k.job_gpu_hours / s.per_char) AS INT)))               AS `GPU-hours`
FROM k
JOIN res r USING (month)
CROSS JOIN (SELECT NULLIF(MAX(job_gpu_hours + nb_gpu_hours), 0) / 40.0 AS per_char FROM k) s   -- the longest bar: 40
ORDER BY k.month DESC, gpu_hours DESC, k.use_case

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A7g. What the pool held at its highest peaks
-- MAGIC Use this cell when A7b shows a peak above `reserved_nodes`. The pool cannot hold more than the reservation, so
-- MAGIC a higher peak means that some units are counted as held when they were not. This cell takes the five days
-- MAGIC with the highest peak. For each day, it lists the nodes that were held at `peak_at` and puts them in groups.
-- MAGIC Each group is one possible cause of the overcount:
-- MAGIC - `job_nodes_on_demand_billed`: the job has on-demand GPU billing lines during the run. The run was probably
-- MAGIC   not on the reservation. Part A finds reserved jobs by accelerator only, and does not do this check.
-- MAGIC - `job_nodes_gpus_assumed`: the task spec gave no GPU count, so the run counts as one node.
-- MAGIC - `job_nodes_over_24h`: the run held its nodes for more than 24 hours. A run that waits for capacity can look
-- MAGIC   like a run that holds it.
-- MAGIC - `nb_nodes_idle_tail`: the last activity of the hold was before `peak_at`. The hold counts only because of
-- MAGIC   the idle timeout after the last activity.
-- MAGIC - `nb_nodes_attach_only`: the hold has an attach and no command. If the session did not get its GPUs, the
-- MAGIC   hold is not real.
-- MAGIC - `nb_nodes_over_24h`: the hold is longer than 24 hours.
-- MAGIC
-- MAGIC A node can be in more than one group. `job_nodes` + `nb_nodes` is equal to `peak_nodes`.
-- MAGIC
-- MAGIC Two columns give a value for the whole day:
-- MAGIC - `minutes_over_cap`: the time on that day when the count was above `reserved_nodes`. A few minutes mean
-- MAGIC   that holds overlap at their ends. Hours mean that the count has units that did not hold a reserved node.
-- MAGIC - `on_demand_nodes_billed`: the on-demand GPU usage that was billed at `peak_at`, as a number of 8-GPU nodes
-- MAGIC   at `dbus_per_gpu_hour`. It reads the billing lines with no notebook ID in all workspaces, and it does not
-- MAGIC   need a job ID on the line. If it is near `peak_nodes` minus `reserved_nodes`, on-demand runs are probably
-- MAGIC   in the count.

-- COMMAND ----------

-- DBTITLE 1,A7g. What the pool held at its highest peaks
WITH pk AS (
  SELECT day, peak_at, peak_nodes
  FROM v_daily_peaks
  WHERE dim = 'pool'
  ORDER BY peak_nodes DESC, day DESC
  LIMIT 5
),
held AS (
  SELECT pk.day, pk.peak_at, pk.peak_nodes, u.workload, u.unit_id,
         CEIL(ROUND(SUM(u.nodes), 6)) AS nodes,
         MIN(u.start_time)            AS start_time,
         MAX(u.end_time)              AS end_time
  FROM pk
  JOIN v_unit_intervals u ON u.start_time <= pk.peak_at AND u.end_time > pk.peak_at
  GROUP BY 1, 2, 3, 4, 5
),
od AS (
  -- job runs held at a peak that have on-demand GPU billing lines for the same job during the run
  SELECT DISTINCT h.day, h.unit_id
  FROM held h
  JOIN v_run_policy r ON h.workload = 'job' AND CAST(r.run_id AS STRING) = h.unit_id
  JOIN v_nb_gpu_billing b
    ON CAST(b.job_id AS STRING) = CAST(r.job_id AS STRING)
   AND b.usage_end_time   > h.start_time
   AND b.usage_start_time < h.end_time
),
la AS (
  SELECT concat(session_id, '#', island) AS unit_id,
         MAX(last_activity) AS last_activity,
         MAX(hold_commands) AS hold_commands
  FROM v_nb_session_policy_resolved
  GROUP BY 1
),
-- the pool's node count over time (whole nodes per unit and part, as in A7 · v_daily_peaks), cut at the midnights of the peak days
iv AS (
  SELECT unit_id, start_time, end_time, CEIL(ROUND(SUM(nodes), 6)) AS nodes
  FROM v_unit_intervals
  GROUP BY 1, 2, 3
),
ev AS (
  SELECT start_time AS t, nodes AS d FROM iv
  UNION ALL
  SELECT end_time, -nodes FROM iv
  UNION ALL
  SELECT CAST(day AS TIMESTAMP), 0 FROM pk
  UNION ALL
  SELECT CAST(date_add(day, 1) AS TIMESTAMP), 0 FROM pk
),
steps AS (
  -- the node count after every change at an instant, and the instant of the next change
  SELECT t, SUM(SUM(d)) OVER (ORDER BY t) AS nodes_held, LEAD(t) OVER (ORDER BY t) AS next_t
  FROM ev
  GROUP BY t
),
oc AS (
  SELECT to_date(s.t) AS day, SUM(TIMESTAMPDIFF(SECOND, s.t, s.next_t)) / 60.0 AS minutes_over_cap
  FROM steps s
  CROSS JOIN v_params p
  WHERE s.nodes_held > p.reserved_gpus / p.nb_gpus
  GROUP BY 1
),
odp AS (
  -- on-demand GPU DBUs per hour at peak_at on lines with no notebook ID, any workspace, as 8-GPU nodes
  SELECT pk.day,
         SUM(b.usage_quantity / GREATEST(TIMESTAMPDIFF(SECOND, b.usage_start_time, b.usage_end_time) / 3600.0, 1.0 / 60))
           / MAX(p.nb_gpus * p.dbus_per_gpu_hour) AS on_demand_nodes_billed
  FROM pk
  JOIN v_nb_gpu_billing b
    ON b.notebook_id IS NULL
   AND b.usage_start_time <= pk.peak_at
   AND b.usage_end_time   >  pk.peak_at
  CROSS JOIN v_params p
  GROUP BY 1
)
SELECT h.day, h.peak_at, h.peak_nodes,
       CAST(MAX(p.reserved_gpus / p.nb_gpus) AS INT)                                                    AS reserved_nodes,
       CAST(ROUND(COALESCE(MAX(oc.minutes_over_cap), 0)) AS INT)                                        AS minutes_over_cap,
       CAST(SUM(IF(h.workload = 'job', h.nodes, 0)) AS INT)                                             AS job_nodes,
       CAST(SUM(IF(h.workload = 'notebook', h.nodes, 0)) AS INT)                                        AS nb_nodes,
       CAST(SUM(IF(od.unit_id IS NOT NULL, h.nodes, 0)) AS INT)                                         AS job_nodes_on_demand_billed,
       ROUND(COALESCE(MAX(odp.on_demand_nodes_billed), 0), 1)                                           AS on_demand_nodes_billed,
       CAST(SUM(IF(h.workload = 'job' AND r.gpus_assumed, h.nodes, 0)) AS INT)                          AS job_nodes_gpus_assumed,
       CAST(SUM(IF(h.workload = 'job' AND TIMESTAMPDIFF(HOUR, h.start_time, h.end_time) >= 24, h.nodes, 0)) AS INT)      AS job_nodes_over_24h,
       CAST(SUM(IF(h.workload = 'notebook' AND la.last_activity < h.peak_at, h.nodes, 0)) AS INT)       AS nb_nodes_idle_tail,
       CAST(SUM(IF(h.workload = 'notebook' AND la.hold_commands = 0, h.nodes, 0)) AS INT)               AS nb_nodes_attach_only,
       CAST(SUM(IF(h.workload = 'notebook' AND TIMESTAMPDIFF(HOUR, h.start_time, h.end_time) >= 24, h.nodes, 0)) AS INT) AS nb_nodes_over_24h
FROM held h
CROSS JOIN v_params p
LEFT JOIN od ON od.day = h.day AND od.unit_id = h.unit_id
LEFT JOIN v_run_policy r ON h.workload = 'job' AND CAST(r.run_id AS STRING) = h.unit_id
LEFT JOIN la ON h.workload = 'notebook' AND la.unit_id = h.unit_id
LEFT JOIN oc ON oc.day = h.day
LEFT JOIN odp ON odp.day = h.day
GROUP BY 1, 2, 3
ORDER BY h.peak_nodes DESC, h.day DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### A7h. Above the reservation: jobs or notebooks?
-- MAGIC The bill pays for `reserved_nodes` at every moment. When jobs and notebooks together count more nodes than
-- MAGIC that, the part above the reservation is an overcount. This cell measures that part in GPU-hours, per month,
-- MAGIC and shows which side it can come from. Units count as whole nodes, as in A7b.
-- MAGIC
-- MAGIC - `gpu_hours_counted`: all GPU-hours that jobs and notebooks count.
-- MAGIC - `gpu_hours_over_cap`: the GPU-hours above the reservation. The overcount is at least this large.
-- MAGIC - `jobs_alone_over_cap`: the GPU-hours above the reservation when only jobs count. This part comes from jobs.
-- MAGIC - `notebooks_alone_over_cap`: the same when only notebooks count. This part comes from notebooks.
-- MAGIC - `job_side_min`: the GPU-hours above the reservation when a notebook hold counts only from its first activity
-- MAGIC   to its last activity. The session was alive in that time, so the node was held. Jobs cause at least this
-- MAGIC   much of the overcount.
-- MAGIC - `notebook_side_max`: `gpu_hours_over_cap` minus `job_side_min`. This part is above the reservation only
-- MAGIC   because of the idle timeout after the last activity. Notebooks cause at most this much, and jobs can
-- MAGIC   cause it too.
-- MAGIC
-- MAGIC The cell finds an overcount only when the count is above the reservation. Below the reservation, the bill
-- MAGIC cannot show an overcount.
-- MAGIC
-- MAGIC A4 · v_job_holds removes the part above the reservation from the job runs. So `gpu_hours_over_cap` must be
-- MAGIC 0 here, and A4b shows what the correction removed.

-- COMMAND ----------

-- DBTITLE 1,A7h. Above the reservation: jobs or notebooks?
WITH iv AS (
  -- whole nodes per unit and part, as in A7 · v_daily_peaks
  SELECT workload, unit_id, start_time, end_time,
         CEIL(ROUND(SUM(nodes), 6)) AS nodes
  FROM v_unit_intervals
  GROUP BY 1, 2, 3, 4
),
act AS (
  -- a notebook hold from its first to its last activity: the session was alive, so the node was held
  SELECT concat(session_id, '#', island) AS unit_id, MIN(hold_start) AS start_time, MAX(activity_end) AS end_time
  FROM v_nb_session_policy_resolved
  GROUP BY 1
),
ev AS (
  -- three counts over time: job nodes, notebook nodes, and notebook nodes between first and last activity
  SELECT start_time AS t, IF(workload = 'job', nodes, 0) AS dj, IF(workload = 'notebook', nodes, 0) AS dn, 0 AS da
  FROM iv
  UNION ALL
  SELECT end_time, IF(workload = 'job', -nodes, 0), IF(workload = 'notebook', -nodes, 0), 0
  FROM iv
  UNION ALL
  SELECT a.start_time, 0, 0, i.nodes
  FROM act a JOIN iv i ON i.workload = 'notebook' AND i.unit_id = a.unit_id
  WHERE a.end_time > a.start_time
  UNION ALL
  SELECT LEAST(a.end_time, i.end_time), 0, 0, -i.nodes
  FROM act a JOIN iv i ON i.workload = 'notebook' AND i.unit_id = a.unit_id
  WHERE a.end_time > a.start_time
  UNION ALL
  -- a zero marker at each midnight, so that no step runs into the next month
  SELECT CAST(d.day AS TIMESTAMP), 0, 0, 0
  FROM (SELECT explode(sequence(to_date(since), to_date(until), INTERVAL 1 DAY)) AS day FROM v_params) d
),
steps AS (
  -- the three counts after every change at an instant, and the instant of the next change
  SELECT t,
         SUM(SUM(dj)) OVER (ORDER BY t) AS job_nodes,
         SUM(SUM(dn)) OVER (ORDER BY t) AS nb_nodes,
         SUM(SUM(da)) OVER (ORDER BY t) AS nb_active_nodes,
         LEAD(t) OVER (ORDER BY t)      AS next_t
  FROM ev
  GROUP BY t
),
seg AS (
  SELECT date_trunc('MONTH', s.t)                                  AS mon,
         TIMESTAMPDIFF(SECOND, s.t, s.next_t) / 3600.0 * p.nb_gpus AS gpu_h,  -- GPU-hours of one node in this step
         s.job_nodes, s.nb_nodes, s.nb_active_nodes,
         p.reserved_gpus / p.nb_gpus                               AS cap
  FROM steps s
  CROSS JOIN v_params p
  WHERE s.next_t IS NOT NULL
)
SELECT COALESCE(CAST(to_date(mon) AS STRING), 'all months')                              AS month,
       ROUND(SUM(gpu_h * (job_nodes + nb_nodes)), 1)                                     AS gpu_hours_counted,
       ROUND(SUM(gpu_h * GREATEST(job_nodes + nb_nodes - cap, 0)), 1)                    AS gpu_hours_over_cap,
       ROUND(SUM(gpu_h * GREATEST(job_nodes - cap, 0)), 1)                               AS jobs_alone_over_cap,
       ROUND(SUM(gpu_h * GREATEST(nb_nodes - cap, 0)), 1)                                AS notebooks_alone_over_cap,
       ROUND(SUM(gpu_h * GREATEST(job_nodes + nb_active_nodes - cap, 0)), 1)             AS job_side_min,
       ROUND(SUM(gpu_h * (GREATEST(job_nodes + nb_nodes - cap, 0)
                          - GREATEST(job_nodes + nb_active_nodes - cap, 0))), 1)         AS notebook_side_max
FROM seg
GROUP BY ROLLUP(mon)
ORDER BY 1

-- COMMAND ----------

-- MAGIC %md
-- MAGIC # Part B: context
-- MAGIC ## B1. Reserved bill per day
-- MAGIC `implied_gpu_hours` = billed DBUs / rate. `reservation_gpu_hours` = reserved_gpus x 24.

-- COMMAND ----------

-- DBTITLE 1,B1 · v_reserved_daily
CREATE OR REPLACE TABLE v_reserved_daily AS
SELECT
  u.usage_date,
  SUM(u.usage_quantity)                            AS reserved_dbus,
  SUM(u.usage_quantity) / MAX(p.dbus_per_gpu_hour) AS implied_gpu_hours,
  MAX(p.reserved_gpus) * 24                        AS reservation_gpu_hours
FROM system.billing.usage u
CROSS JOIN v_params p
WHERE u.product_features.ai_runtime.compute_type = 'RESERVED_COMPUTE'
  AND u.usage_start_time >= p.since
  AND u.usage_start_time < p.until
GROUP BY 1

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### B1a. Bill vs attributed GPU-hold per day
-- MAGIC Hours by run-start / attach date, so long runs land on their first day.

-- COMMAND ----------

-- DBTITLE 1,B1a. Bill vs attributed GPU-hold per day
SELECT d.usage_date,
       ROUND(d.reserved_dbus, 2)                                          AS reserved_dbus,
       ROUND(d.implied_gpu_hours, 1)                                      AS implied_gpu_hours,
       d.reservation_gpu_hours,
       ROUND(j.job_gpu_hours, 1)                                          AS job_gpu_hours,
       ROUND(j.nb_gpu_hours, 1)                                           AS nb_gpu_hours,
       ROUND(COALESCE(j.job_gpu_hours, 0) + COALESCE(j.nb_gpu_hours, 0), 1) AS attributed_gpu_hours,
       ROUND((j.job_gpu_hours + j.nb_gpu_hours) * p.dbus_per_gpu_hour, 2) AS attributed_dbus
FROM v_reserved_daily d
CROSS JOIN v_params p
LEFT JOIN (
  SELECT to_date(start_time) AS usage_date,
         SUM(IF(workload = 'job',      hold_s * gpus, 0)) / 3600.0 AS job_gpu_hours,
         SUM(IF(workload = 'notebook', hold_s * gpus, 0)) / 3600.0 AS nb_gpu_hours
  FROM v_attributed GROUP BY 1
) j USING (usage_date)
ORDER BY d.usage_date DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### B1b. Bill vs attributed GPU-hold per week
-- MAGIC B1a summed by week, which smooths out holds that start on one day and run into the next. Compare
-- MAGIC `attributed_gpu_hours` with `implied_gpu_hours` (what the reserved bill paid for): `attributed_share` above 1
-- MAGIC means hold time is overcounted. Below 1 is expected; the rest is reserved capacity nobody held.

-- COMMAND ----------

-- DBTITLE 1,B1b. Bill vs attributed GPU-hold per week
SELECT date_trunc('WEEK', d.usage_date)                                              AS week,
       COUNT(*)                                                                      AS days,
       ROUND(SUM(d.implied_gpu_hours), 1)                                            AS implied_gpu_hours,
       SUM(d.reservation_gpu_hours)                                                  AS reservation_gpu_hours,
       ROUND(SUM(COALESCE(j.job_gpu_hours, 0)), 1)                                   AS job_gpu_hours,
       ROUND(SUM(COALESCE(j.nb_gpu_hours, 0)), 1)                                    AS nb_gpu_hours,
       ROUND(SUM(COALESCE(j.job_gpu_hours, 0) + COALESCE(j.nb_gpu_hours, 0)), 1)     AS attributed_gpu_hours,
       ROUND(SUM(COALESCE(j.job_gpu_hours, 0) + COALESCE(j.nb_gpu_hours, 0))
             / NULLIF(SUM(d.implied_gpu_hours), 0), 2)                               AS attributed_share
FROM v_reserved_daily d
LEFT JOIN (
  SELECT to_date(start_time) AS usage_date,
         SUM(IF(workload = 'job',      hold_s * gpus, 0)) / 3600.0 AS job_gpu_hours,
         SUM(IF(workload = 'notebook', hold_s * gpus, 0)) / 3600.0 AS nb_gpu_hours
  FROM v_attributed GROUP BY 1
) j USING (usage_date)
GROUP BY 1
ORDER BY 1 DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### B1b chart. The bill and the attributed GPU-hours
-- MAGIC The first row is the whole window, and each row below it is one week. 40 characters are the GPU-hours that
-- MAGIC the reserved bill pays for in that row (`implied_gpu_hours`).
-- MAGIC - `█`: the part that the job runs held.
-- MAGIC - `▓`: the part that the notebook holds held.
-- MAGIC - `░`: capacity that no unit held.
-- MAGIC
-- MAGIC If a bar is longer than 40 characters, the notebook counts more than the bill paid for.

-- COMMAND ----------

-- DBTITLE 1,B1b chart. The bill and the attributed GPU-hours
WITH j AS (
  SELECT to_date(start_time) AS usage_date,
         SUM(IF(workload = 'job',      hold_s * gpus, 0)) / 3600.0 AS job_gpu_hours,
         SUM(IF(workload = 'notebook', hold_s * gpus, 0)) / 3600.0 AS nb_gpu_hours
  FROM v_attributed
  GROUP BY 1
),
x AS (
  SELECT date_trunc('WEEK', d.usage_date) AS week, d.implied_gpu_hours,
         COALESCE(j.job_gpu_hours, 0) AS job_gpu_hours, COALESCE(j.nb_gpu_hours, 0) AS nb_gpu_hours
  FROM v_reserved_daily d
  LEFT JOIN j USING (usage_date)
),
w AS (
  -- one row for each week, and one row for the whole window. c1 and c2 are the ends of the two parts in characters.
  SELECT y.*,
         CAST(ROUND(40 * jobs / NULLIF(bill, 0)) AS INT)        AS c1,
         CAST(ROUND(40 * (jobs + nb) / NULLIF(bill, 0)) AS INT) AS c2
  FROM (
    SELECT week, COUNT(*) AS days, SUM(implied_gpu_hours) AS bill, SUM(job_gpu_hours) AS jobs, SUM(nb_gpu_hours) AS nb
    FROM x
    GROUP BY ROLLUP(week)
  ) y
)
SELECT COALESCE(CAST(to_date(week) AS STRING), 'whole window')              AS week,
       days,
       ROUND(bill, 1)                                                       AS implied_gpu_hours,
       ROUND(jobs, 1)                                                       AS job_gpu_hours,
       ROUND(nb, 1)                                                         AS nb_gpu_hours,
       ROUND(100 * (jobs + nb) / NULLIF(bill, 0), 1)                        AS attributed_percent,
       concat(repeat('█', c1), repeat('▓', c2 - c1), repeat('░', 40 - c2))  AS `40 characters = the bill`
FROM w
ORDER BY w.week IS NOT NULL, w.week DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## B2. 8xH100 billed per workload
-- MAGIC Non-reserved serverless GPU / AIR rows whose per-workload hourly burn rate is at least 85% of one 8-GPU node
-- MAGIC at `dbus_per_gpu_hour` (A10 and 1xH100 are far below). Covers both billing schemas: serverless_gpu notebook
-- MAGIC rows have compute_type NULL and no pool ID. No lower date bound; rows before `since` are labeled.

-- COMMAND ----------

-- DBTITLE 1,B2. 8xH100 billed per workload
WITH gpu_rows AS (
  SELECT u.usage_date, u.usage_start_time, u.usage_end_time, u.usage_quantity, u.sku_name,
         u.billing_origin_product,
         COALESCE(u.product_features.ai_runtime.compute_type, 'NULL (serverless_gpu schema)') AS compute_type,
         u.product_features.serverless_gpu.workload_type                                      AS sgc_workload_type,
         COALESCE(u.usage_metadata.ai_runtime_workload_id, u.usage_metadata.job_run_id,
                  u.usage_metadata.notebook_id)                                               AS workload_key,
         u.usage_metadata.usage_policy_id
  FROM system.billing.usage u
  WHERE (u.product_features.ai_runtime IS NOT NULL OR u.product_features.serverless_gpu IS NOT NULL)
    AND COALESCE(u.product_features.ai_runtime.compute_type, '') <> 'RESERVED_COMPUTE'
),
per_workload_hour AS (
  SELECT workload_key, date_trunc('HOUR', usage_start_time) AS hour,
         SUM(usage_quantity)
           / GREATEST(TIMESTAMPDIFF(SECOND, MIN(usage_start_time), MAX(usage_end_time)) / 3600.0, 1.0 / 60) AS dbu_per_hour
  FROM gpu_rows
  GROUP BY 1, 2
)
SELECT g.usage_date,
       IF(g.usage_start_time < p.since, 'before since', 'in window') AS period,
       g.billing_origin_product, g.compute_type, g.sgc_workload_type, g.sku_name,
       COUNT(DISTINCT g.workload_key)    AS workloads,
       COUNT(DISTINCT g.usage_policy_id) AS policies,
       ROUND(SUM(g.usage_quantity), 2)   AS dbus
FROM gpu_rows g
JOIN per_workload_hour w
  ON w.workload_key = g.workload_key AND w.hour = date_trunc('HOUR', g.usage_start_time)
CROSS JOIN v_params p
WHERE w.dbu_per_hour >= 0.85 * 8 * p.dbus_per_gpu_hour
GROUP BY ALL
ORDER BY g.usage_date

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## B3. Billed DBUs per usage policy, all products
-- MAGIC Everything billed to each policy for the window, plus the reserved node uptime (no policy) for comparison.
-- MAGIC These are the policies' non-reserved costs, separate from A5.

-- COMMAND ----------

-- DBTITLE 1,B3. Billed DBUs per usage policy, all products
SELECT
  CASE WHEN u.product_features.ai_runtime.compute_type = 'RESERVED_COMPUTE' THEN 'reserved node uptime (no policy)'
       WHEN u.usage_metadata.usage_policy_id IS NOT NULL                  THEN 'policy'
       ELSE                                                                     'no policy (other)' END AS bucket,
  u.usage_metadata.usage_policy_id AS policy_id,
  u.billing_origin_product,
  ROUND(SUM(u.usage_quantity), 2)  AS dbus
FROM system.billing.usage u
CROSS JOIN v_params p
WHERE u.usage_start_time >= p.since
  AND u.usage_start_time < p.until
  AND u.usage_unit = 'DBU'
GROUP BY ALL
ORDER BY bucket, policy_id, dbus DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Not covered yet
-- MAGIC - Notebooks are attributed by inference (Part N header): reserved by elimination, policy from the notebook's
-- MAGIC   other billed usage, GPUs = `nb_gpus`. The direct record (AICM session-create activity log: accelerator,
-- MAGIC   guaranteed capacity ID, notebook ID, usage policy) is internal, not in any system table.
-- MAGIC - Notebook GPU-pool attaches (pool ID set in the Environment panel) and `@distributed` launches from a notebook
-- MAGIC   aren't checked to produce an AIR session ID in `attachNotebook`.
-- MAGIC - Tasks that get a GPU through `compute.hardware_accelerator` (e.g. a notebook task on GPU_8xH100) instead of
-- MAGIC   ai_runtime_task aren't in A1.
-- MAGIC - `update` requests that remove the policy via fields_to_remove are treated as "unchanged".
-- MAGIC - Policy changes made by an admin in the console don't go through the jobs API fields read here.

-- COMMAND ----------

-- MAGIC %md
-- MAGIC # Part C: check of the wait against a record
-- MAGIC ## C1. The system metrics of each job run
-- MAGIC A4 decides the wait of a job run from the order of the runs. No audit record and no billing line has the
-- MAGIC moment when a run got its nodes. The MLflow system tables can have it. Per a code reading (not verified
-- MAGIC hands-on):
-- MAGIC - An AIR task makes an MLflow run at the submission of the job run. So the start time of the MLflow run is
-- MAGIC   the submission. The tag `mlflow.databricks.taskRunID` on the MLflow run has the ID of the task run.
-- MAGIC - A container on each node of the run writes system metrics (CPU, GPU, memory) to that MLflow run while the
-- MAGIC   node runs. The names of these metrics start with `system/`. A run of an AIR task has them with no setup.
-- MAGIC
-- MAGIC So the first system metric of a run comes a short time after the run got its nodes. The last one comes near
-- MAGIC its end.
-- MAGIC
-- MAGIC `v_run_mlflow` has the MLflow run of each reserved task run of Part A. `v_run_metrics` has one row for each
-- MAGIC of those task runs:
-- MAGIC - `mlflow_run_id`, `mlflow_created`: the MLflow run with the tag of this task run, and its start time.
-- MAGIC - `first_metric`, `last_metric`: the time of the first system metric and of the last one.
-- MAGIC - `metric_nodes`: the number of nodes that wrote system metrics.
-- MAGIC - `metric_points`: the number of values of the CPU metric. The cell reads only this metric of each node.
-- MAGIC
-- MAGIC The two cells read `system.mlflow.runs_latest` and `system.mlflow.run_metrics_history` (the date literals
-- MAGIC are `since` minus 7 days). The metrics table is large, so the second cell can be slow. A user who is not an
-- MAGIC account admin sees only the MLflow runs that the user can read. If the schema `system.mlflow` is not there,
-- MAGIC the first cell gives an error. No cell above Part C reads these tables, so Parts A, N and B are complete
-- MAGIC without them.
-- MAGIC
-- MAGIC This part changes no attribution. It is a check of A4.

-- COMMAND ----------

-- DBTITLE 1,C1 · v_run_mlflow
CREATE OR REPLACE TABLE v_run_mlflow AS
-- the MLflow run of each reserved task run: the AIR task writes the ID of the task run as a tag on it
SELECT CAST(r.run_id AS STRING) AS run_id,
       m.run_id                 AS mlflow_run_id,
       m.start_time             AS mlflow_created
FROM v_run_policy r
JOIN system.mlflow.runs_latest m
  ON m.tags['mlflow.databricks.taskRunID'] = CAST(r.run_id AS STRING)
WHERE m.start_time >= TIMESTAMP '2026-07-27 19:00:00 UTC'  -- since minus 7 days (literal)
QUALIFY ROW_NUMBER() OVER (PARTITION BY r.run_id ORDER BY m.start_time) = 1

-- COMMAND ----------

-- DBTITLE 1,C1 · v_run_metrics
CREATE OR REPLACE TABLE v_run_metrics AS
WITH mt AS (
  -- the system metrics of those MLflow runs: a container on each node of the run writes them while the node runs.
  -- The CPU metric of each node is sufficient, and the table is large.
  SELECT h.run_id                                                                         AS mlflow_run_id,
         MIN(h.metric_time)                                                               AS first_metric,
         MAX(h.metric_time)                                                               AS last_metric,
         COUNT(DISTINCT NULLIF(regexp_extract(h.metric_name, '^system/([^/]+)/', 1), '')) AS metric_nodes,
         COUNT(*)                                                                         AS metric_points
  FROM system.mlflow.run_metrics_history h
  WHERE h.metric_time >= TIMESTAMP '2026-07-27 19:00:00 UTC'  -- since minus 7 days (literal)
    AND h.metric_name LIKE 'system/%cpu_utilization_percentage'
    AND h.run_id IN (SELECT mlflow_run_id FROM v_run_mlflow)
  GROUP BY 1
)
SELECT CAST(r.run_id AS STRING) AS run_id,
       ml.mlflow_run_id, ml.mlflow_created,
       mt.first_metric, mt.last_metric, mt.metric_nodes, mt.metric_points
FROM v_run_policy r
LEFT JOIN v_run_mlflow ml ON ml.run_id = CAST(r.run_id AS STRING)
LEFT JOIN mt ON mt.mlflow_run_id = ml.mlflow_run_id

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### C1a. Job runs that have a record of their time on the nodes
-- MAGIC This cell counts the reserved task runs that have an MLflow run, and the runs that have system metrics. It
-- MAGIC has one row for each result state, and the row 'all'.
-- MAGIC - `with_mlflow_run`: the runs for which `system.mlflow.runs_latest` has an MLflow run with the tag.
-- MAGIC - `with_metrics`: the runs that also have system metrics. Only these runs are in C1b.
-- MAGIC - `nodes_agree`: the runs where `metric_nodes` is equal to the nodes of the run in Part A (`gpus` / `nb_gpus`).
-- MAGIC - `more_nodes_in_metrics`: the runs with more nodes in the metrics. Part A counts too few GPUs for them.
-- MAGIC - `fewer_nodes_in_metrics`: the runs with fewer nodes in the metrics. Part A can count too many GPUs for
-- MAGIC   them, or one node wrote no metrics.
-- MAGIC
-- MAGIC If `with_mlflow_run` is 0, the MLflow runs do not have the tag, or the user cannot read them.

-- COMMAND ----------

-- DBTITLE 1,C1a. Job runs that have a record of their time on the nodes
SELECT result_state, task_runs, with_mlflow_run, with_metrics, nodes_agree, more_nodes_in_metrics, fewer_nodes_in_metrics
FROM (
  SELECT CASE WHEN GROUPING(r.result_state) = 1 THEN 'all' ELSE COALESCE(r.result_state, '(no state)') END AS result_state,
         GROUPING(r.result_state)                                           AS is_total,
         COUNT(*)                                                           AS task_runs,
         COUNT(m.mlflow_run_id)                                             AS with_mlflow_run,
         COUNT(m.first_metric)                                              AS with_metrics,
         SUM(IF(m.metric_nodes = CEIL(ROUND(r.gpus / p.nb_gpus, 6)), 1, 0)) AS nodes_agree,
         SUM(IF(m.metric_nodes > CEIL(ROUND(r.gpus / p.nb_gpus, 6)), 1, 0)) AS more_nodes_in_metrics,
         SUM(IF(m.metric_nodes < CEIL(ROUND(r.gpus / p.nb_gpus, 6)), 1, 0)) AS fewer_nodes_in_metrics
  FROM v_run_policy r
  CROSS JOIN v_params p
  LEFT JOIN v_run_metrics m ON m.run_id = CAST(r.run_id AS STRING)
  GROUP BY ROLLUP(r.result_state)
)
ORDER BY is_total, task_runs DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### C1b. The wait of A4 against the record
-- MAGIC This cell compares two times for each job run with system metrics. The first is the time that A4 keeps for
-- MAGIC the run. The second is the time when the run wrote system metrics. The cell has one row for each
-- MAGIC `wait_shape` of A4c, and the row 'all'.
-- MAGIC - `runs_with_metrics`: the runs in the row.
-- MAGIC - `p50_minutes_to_first_metric`, `p90_minutes_to_first_metric`: the minutes from the start of the counted
-- MAGIC   time to the first system metric. For a run with no wait, this is the time to start its containers. For a
-- MAGIC   run that waits, it is the wait plus that start.
-- MAGIC - `wait_gpu_hours`: the GPU-hours that A4 removes from these runs.
-- MAGIC - `gpu_hours_before_first_metric`: the GPU-hours from the start of the counted time to the first metric. The
-- MAGIC   real wait of these runs is at most this much.
-- MAGIC - `kept_before_first_metric`: the GPU-hours before the first metric that A4 keeps. A few minutes for each run
-- MAGIC   are the start of its containers. More than that is time when the run did not have its nodes.
-- MAGIC - `removed_in_time_of_metrics`: the GPU-hours that A4 removes between the first metric and the last one. The
-- MAGIC   run wrote metrics in that time, so it was on its nodes. This must be near 0. A larger value means that A4
-- MAGIC   put a wait on the wrong run.
-- MAGIC
-- MAGIC To find the start of the containers of one run, divide `kept_before_first_metric` by `runs_with_metrics` in
-- MAGIC the row '1. no wait'. In the other rows, a value far above that for each run is an overcount.

-- COMMAND ----------

-- DBTITLE 1,C1b. The wait of A4 against the record
WITH j AS (
  -- each job run that has metrics: its counted time, its nodes, and the time when its metrics start and end
  SELECT a.unit_id, a.gpus, a.counted_hold_s, a.hold_s, a.wait_s, a.hold_end, r.result_state,
         timestampadd(SECOND, -CAST(a.counted_hold_s AS INT), a.hold_end) AS start_time,
         GREATEST(m.first_metric, timestampadd(SECOND, -CAST(a.counted_hold_s AS INT), a.hold_end)) AS rec_start,
         LEAST(m.last_metric, a.hold_end)                                 AS rec_end
  FROM v_attributed a
  JOIN v_run_metrics m ON m.run_id = a.unit_id AND m.first_metric IS NOT NULL
  LEFT JOIN v_run_policy r ON CAST(r.run_id AS STRING) = a.unit_id
  WHERE a.workload = 'job' AND a.counted_hold_s > 0 AND a.hold_end IS NOT NULL
),
h AS (
  -- the parts of each run on its nodes (A4 · v_job_holds), and how much of them is in the time of the metrics
  SELECT j.unit_id, COUNT(*) AS parts, MAX(k.end_time) AS last_end,
         SUM(GREATEST(TIMESTAMPDIFF(SECOND, GREATEST(k.start_time, j.rec_start), LEAST(k.end_time, j.rec_end)), 0)) AS both_s,
         SUM(GREATEST(TIMESTAMPDIFF(SECOND, k.start_time, LEAST(k.end_time, j.rec_start)), 0))                      AS early_s
  FROM j
  JOIN v_job_holds k ON k.unit_id = j.unit_id
  GROUP BY 1
),
c AS (
  SELECT j.*,
         CASE WHEN j.wait_s = 0                                THEN '1. no wait'
              WHEN h.parts = 1 AND h.last_end = j.hold_end     THEN '2. waits at its start only'
              WHEN h.parts IS NOT NULL                         THEN '3. loses its nodes after it had them'
              WHEN j.result_state = 'SUCCEEDED'                THEN '4. no time on a node, succeeded'
              ELSE                                                  '5. no time on a node, not succeeded' END AS wait_shape,
         TIMESTAMPDIFF(SECOND, j.start_time, j.rec_start)                                  AS lag_s,
         GREATEST(TIMESTAMPDIFF(SECOND, j.rec_start, j.rec_end), 0)                        AS rec_s,
         COALESCE(h.both_s, 0)                                                             AS both_s,
         COALESCE(h.early_s, 0)                                                            AS early_s
  FROM j
  LEFT JOIN h USING (unit_id)
)
SELECT COALESCE(wait_shape, 'all')                                    AS wait_shape,
       COUNT(*)                                                       AS runs_with_metrics,
       ROUND(percentile(lag_s, 0.5) / 60.0, 1)                        AS p50_minutes_to_first_metric,
       ROUND(percentile(lag_s, 0.9) / 60.0, 1)                        AS p90_minutes_to_first_metric,
       ROUND(SUM(wait_s * gpus) / 3600.0, 1)                          AS wait_gpu_hours,
       ROUND(SUM(lag_s * gpus) / 3600.0, 1)                           AS gpu_hours_before_first_metric,
       ROUND(SUM(early_s * gpus) / 3600.0, 1)                         AS kept_before_first_metric,
       ROUND(SUM((rec_s - both_s) * gpus) / 3600.0, 1)                AS removed_in_time_of_metrics
FROM c
GROUP BY ROLLUP(wait_shape)
ORDER BY 1

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ### C1b chart. The wait of A4 against the record
-- MAGIC One row for each job run. The chart has the 24 runs where A4 and the record differ most. The two bars of a
-- MAGIC row start at the start of the counted time of the run, and they have the same scale. The longest run is 40
-- MAGIC characters.
-- MAGIC - `A4`: `█` is the time that A4 keeps. The run is on its nodes. `▒` is the wait that A4 takes out.
-- MAGIC - `system metrics`: `▀` is the time when the run wrote system metrics. The run was on its nodes in this time.
-- MAGIC
-- MAGIC `█` to the left of the first `▀` is time that A4 keeps before the first metric. A short part there is the
-- MAGIC start of the containers. A long part is time when the run did not have its nodes. `▒` above `▀` is a wait
-- MAGIC that A4 put on a run that was on its nodes.
-- MAGIC
-- MAGIC `removed_in_time_of_metrics` and `kept_before_first_metric` are the GPU-hours of these two differences for the
-- MAGIC run. C1b has the totals.

-- COMMAND ----------

-- DBTITLE 1,C1b chart. The wait of A4 against the record
WITH j AS (
  -- each job run that has metrics: its counted time, and the time when its metrics start and end (as in C1b)
  SELECT a.unit_id, a.gpus, a.wait_s,
         timestampadd(SECOND, -CAST(a.counted_hold_s AS INT), a.hold_end)                           AS start_time,
         a.hold_end                                                                                 AS end_time,
         GREATEST(m.first_metric, timestampadd(SECOND, -CAST(a.counted_hold_s AS INT), a.hold_end)) AS rec_start,
         LEAST(m.last_metric, a.hold_end)                                                           AS rec_end
  FROM v_attributed a
  JOIN v_run_metrics m ON m.run_id = a.unit_id AND m.first_metric IS NOT NULL
  WHERE a.workload = 'job' AND a.counted_hold_s > 0 AND a.hold_end IS NOT NULL
),
h AS (
  -- the parts of each run on its nodes (A4 · v_job_holds): the seconds in the time of the metrics, and before it
  SELECT j.unit_id,
         SUM(GREATEST(TIMESTAMPDIFF(SECOND, GREATEST(k.start_time, j.rec_start), LEAST(k.end_time, j.rec_end)), 0)) AS both_s,
         SUM(GREATEST(TIMESTAMPDIFF(SECOND, k.start_time, LEAST(k.end_time, j.rec_start)), 0))                      AS early_s
  FROM j
  JOIN v_job_holds k ON k.unit_id = j.unit_id
  GROUP BY 1
),
c AS (
  SELECT j.*,
         TIMESTAMPDIFF(SECOND, j.start_time, j.rec_start)                                   AS lag_s,
         GREATEST(TIMESTAMPDIFF(SECOND, j.rec_start, j.rec_end) - COALESCE(h.both_s, 0), 0) AS removed_s,
         COALESCE(h.early_s, 0)                                                             AS early_s
  FROM j
  LEFT JOIN h USING (unit_id)
),
top AS (
  -- the 24 runs where A4 and the record differ most. A run with no wait has only the start of its containers
  -- before its first metric. The median of those runs is that start, and it is not a difference.
  SELECT c.*, (c.removed_s + GREATEST(c.early_s - s.startup_s, 0)) * c.gpus AS differs
  FROM c
  CROSS JOIN (SELECT COALESCE(percentile(IF(wait_s = 0, lag_s, NULL), 0.5), 0) AS startup_s FROM c) s
  ORDER BY differs DESC, c.unit_id
  LIMIT 24
),
slots AS (
  -- character i of a run is the time from i to i + 1 on the scale, from the start of its counted time.
  -- The longest run is 40 characters. a and b are the start and the end of the character, in seconds.
  SELECT t.unit_id, x.i,
         unix_timestamp(t.start_time) + x.i * s.s_per_char                                          AS a,
         LEAST(unix_timestamp(t.start_time) + (x.i + 1) * s.s_per_char, unix_timestamp(t.end_time)) AS b,
         unix_timestamp(t.rec_start)                                                                AS rec_a,
         unix_timestamp(t.rec_end)                                                                  AS rec_b
  FROM top t
  CROSS JOIN (SELECT MAX(unix_timestamp(end_time) - unix_timestamp(start_time)) / 40.0 AS s_per_char FROM top) s
  CROSS JOIN (SELECT explode(sequence(0, 39)) AS i) x
  WHERE x.i * s.s_per_char < unix_timestamp(t.end_time) - unix_timestamp(t.start_time)
),
cells AS (
  -- for each character: its seconds, the seconds of them on the nodes, and the seconds of them with metrics
  SELECT s.unit_id, s.i,
         s.b - s.a                                                 AS counted_s,
         -- LEAST and GREATEST ignore a NULL, so a character with no part of the run must give 0
         COALESCE(SUM(IF(k.unit_id IS NULL, 0, GREATEST(LEAST(unix_timestamp(k.end_time), s.b)
                                                        - GREATEST(unix_timestamp(k.start_time), s.a), 0))), 0) AS held_s,
         GREATEST(LEAST(s.rec_b, s.b) - GREATEST(s.rec_a, s.a), 0) AS metric_s
  FROM slots s
  LEFT JOIN v_job_holds k
    ON k.unit_id = s.unit_id AND unix_timestamp(k.end_time) > s.a AND unix_timestamp(k.start_time) < s.b
  GROUP BY s.unit_id, s.i, s.a, s.b, s.rec_a, s.rec_b
),
drawn AS (
  -- a character shows the state of the longer part of its time
  SELECT unit_id,
         array_join(transform(array_sort(collect_list(struct(i, IF(held_s * 2 >= counted_s, '█', '▒') AS c))),
                              x -> x.c), '') AS a4,
         array_join(transform(array_sort(collect_list(struct(i, IF(metric_s * 2 >= counted_s, '▀', '░') AS c))),
                              x -> x.c), '') AS metrics
  FROM cells
  GROUP BY 1
)
SELECT t.unit_id                                                                      AS run_id,
       CAST(CEIL(ROUND(t.gpus / p.nb_gpus, 6)) AS INT)                                AS nodes,
       ROUND((unix_timestamp(t.end_time) - unix_timestamp(t.start_time)) / 3600.0, 1) AS counted_hours,
       ROUND(t.lag_s / 60.0, 1)                                                       AS minutes_to_first_metric,
       d.a4                                                                           AS `A4`,
       d.metrics                                                                      AS `system metrics`,
       ROUND(t.removed_s * t.gpus / 3600.0, 1)                                        AS removed_in_time_of_metrics,
       ROUND(t.early_s * t.gpus / 3600.0, 1)                                          AS kept_before_first_metric
FROM top t
CROSS JOIN v_params p
JOIN drawn d USING (unit_id)
ORDER BY t.differs DESC, t.unit_id
