-- Databricks notebook source
-- MAGIC %md
-- MAGIC # Reserved AIR GPU capacity: Genie serving layer
-- MAGIC
-- MAGIC This notebook builds the tables, view, and Unity Catalog Metric Views for the **AIR GPU capacity and usage**
-- MAGIC Genie Agent. It reads the stage tables that `reserved_gpu_attribution` writes (`v_params`, `v_attributed`,
-- MAGIC `v_job_holds`, `v_unit_intervals`, `v_daily_peaks`, `v_policy_use_cases`, `v_user_teams`). It does not change
-- MAGIC any attribution logic.
-- MAGIC
-- MAGIC Run `reserved_gpu_attribution` first (at least from `A4 · v_attributed_raw` down). Then fill in `G0` below and
-- MAGIC run this notebook top to bottom. Re-run this notebook whenever you refresh `reserved_gpu_attribution`.
-- MAGIC
-- MAGIC **Objects exposed to Genie (4 total):**
-- MAGIC - `mv_gpu_workloads` (Metric View on `g_workloads`): workload size, duration, kick-off time, modeled admission
-- MAGIC   wait, and shiftability.
-- MAGIC - `mv_pool_capacity_hourly` (Metric View on `g_pool_hourly`): hourly pool saturation, full-capacity frequency,
-- MAGIC   spare headroom, unused reservation, and queue demand.
-- MAGIC - `mv_gpu_usage_hourly` (Metric View on `g_usage_hourly`): hourly GPU-hours, DBUs, time-of-day profiles, and
-- MAGIC   congested-window footprint by team, use case, user, and policy.
-- MAGIC - `g_daily_peaks` (View on `v_daily_peaks`): daily peak concurrent nodes and share of the reserved pool.
-- MAGIC
-- MAGIC **Time zones:** Calendar columns convert instants to US Eastern (`America/New_York`) for FinOps viewers and also
-- MAGIC include India Standard Time (`Asia/Kolkata`) hours and time bands, because some teams operate from India.

-- COMMAND ----------

-- DBTITLE 1,G0 · scratch schema
-- Set this to the same catalog and schema you used in reserved_gpu_attribution (A0 · scratch schema).
USE <catalog>.<schema>;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## G1 · g_pool_hourly
-- MAGIC One row per hour from `since` to `until` (`v_params`). An exact event sweep over `v_unit_intervals` computes peak
-- MAGIC concurrent nodes, minutes at full capacity (100% of reserved nodes), minutes at high utilization (80% or more),
-- MAGIC average used nodes, and spare headroom. Wait intervals from `v_attributed` minus `v_job_holds` give hourly queue
-- MAGIC demand (`wait_gpu_hours`, `queued_jobs`).

-- COMMAND ----------

-- DBTITLE 1,G1 · g_pool_hourly
CREATE OR REPLACE TABLE g_pool_hourly AS
WITH p AS (
  SELECT since, until, reserved_gpus, nb_gpus,
         CAST(reserved_gpus / nb_gpus AS INT)                     AS reserved_nodes,
         CAST(CEIL(reserved_gpus / nb_gpus * 0.8) AS INT)         AS high_util_nodes
  FROM v_params
),
hours AS (
  SELECT h                                                        AS hour_start_utc,
         GREATEST(h, p.since)                                     AS win_start,
         LEAST(timestampadd(HOUR, 1, h), p.until)                 AS win_end,
         p.reserved_gpus,
         p.nb_gpus,
         p.reserved_nodes,
         p.high_util_nodes
  FROM p
  LATERAL VIEW explode(sequence(date_trunc('HOUR', p.since),
                                date_trunc('HOUR', p.until),
                                INTERVAL 1 HOUR)) t AS h
  WHERE LEAST(timestampadd(HOUR, 1, h), p.until) > GREATEST(h, p.since)
),
-- Collapse shared notebook holds to whole nodes for pool concurrency (matches A7 · v_daily_peaks).
unit_iv AS (
  SELECT workload, unit_id, start_time, end_time,
         CAST(CEIL(ROUND(SUM(nodes), 6)) AS INT) AS nodes
  FROM v_unit_intervals
  GROUP BY 1, 2, 3, 4
),
ev AS (
  SELECT start_time AS t, IF(workload = 'job', nodes, 0) AS dj, IF(workload = 'notebook', nodes, 0) AS dn FROM unit_iv
  UNION ALL
  SELECT end_time, IF(workload = 'job', -nodes, 0), IF(workload = 'notebook', -nodes, 0) FROM unit_iv
  UNION ALL
  SELECT win_start, 0, 0 FROM hours
  UNION ALL
  SELECT win_end, 0, 0 FROM hours
),
steps AS (
  SELECT t,
         SUM(SUM(dj)) OVER (ORDER BY t) AS job_nodes,
         SUM(SUM(dn)) OVER (ORDER BY t) AS nb_nodes,
         LEAD(t) OVER (ORDER BY t)      AS next_t
  FROM ev
  GROUP BY t
),
hourly_sweep AS (
  SELECT h.hour_start_utc,
         CAST(MAX(s.job_nodes + s.nb_nodes) AS INT)               AS peak_nodes_held,
         CAST(MAX(s.job_nodes) AS INT)                            AS peak_job_nodes,
         CAST(MAX(s.nb_nodes) AS INT)                             AS peak_nb_nodes,
         SUM(IF(s.job_nodes + s.nb_nodes >= h.reserved_nodes,
                TIMESTAMPDIFF(SECOND, s.t, s.next_t), 0)) / 60.0  AS minutes_at_capacity,
         SUM(IF(s.job_nodes + s.nb_nodes >= h.high_util_nodes,
                TIMESTAMPDIFF(SECOND, s.t, s.next_t), 0)) / 60.0  AS minutes_high_utilization,
         SUM((s.job_nodes + s.nb_nodes) * TIMESTAMPDIFF(SECOND, s.t, s.next_t))
           / NULLIF(SUM(TIMESTAMPDIFF(SECOND, s.t, s.next_t)), 0) AS avg_used_nodes,
         SUM(s.job_nodes * TIMESTAMPDIFF(SECOND, s.t, s.next_t))
           / NULLIF(SUM(TIMESTAMPDIFF(SECOND, s.t, s.next_t)), 0) AS avg_job_nodes,
         SUM(s.nb_nodes * TIMESTAMPDIFF(SECOND, s.t, s.next_t))
           / NULLIF(SUM(TIMESTAMPDIFF(SECOND, s.t, s.next_t)), 0) AS avg_nb_nodes
  FROM hours h
  JOIN steps s
    ON s.next_t IS NOT NULL
   AND s.next_t > s.t
   AND s.t >= h.win_start
   AND s.t < h.win_end
  GROUP BY h.hour_start_utc
),
-- Exact per-hour GPU-hours from v_unit_intervals, clipped to each hour's [win_start, win_end].
usage_by_hour AS (
  SELECT h.hour_start_utc,
         SUM(x.nodes * p.nb_gpus * GREATEST(TIMESTAMPDIFF(SECOND,
               GREATEST(x.start_time, h.win_start),
               LEAST(x.end_time, h.win_end)), 0)) / 3600.0 AS used_gpu_hours,
         SUM(IF(x.workload = 'job', x.nodes * p.nb_gpus * GREATEST(TIMESTAMPDIFF(SECOND,
               GREATEST(x.start_time, h.win_start),
               LEAST(x.end_time, h.win_end)), 0), 0)) / 3600.0 AS job_gpu_hours,
         SUM(IF(x.workload = 'notebook', x.nodes * p.nb_gpus * GREATEST(TIMESTAMPDIFF(SECOND,
               GREATEST(x.start_time, h.win_start),
               LEAST(x.end_time, h.win_end)), 0), 0)) / 3600.0 AS notebook_gpu_hours
  FROM (
    SELECT i.workload, i.nodes, i.start_time, i.end_time, hr
    FROM v_unit_intervals i
    LATERAL VIEW explode(sequence(date_trunc('HOUR', i.start_time),
                                  date_trunc('HOUR', i.end_time),
                                  INTERVAL 1 HOUR)) t AS hr
  ) x
  JOIN hours h ON h.hour_start_utc = x.hr
  CROSS JOIN p
  WHERE GREATEST(TIMESTAMPDIFF(SECOND,
          GREATEST(x.start_time, h.win_start),
          LEAST(x.end_time, h.win_end)), 0) > 0
  GROUP BY h.hour_start_utc
),
-- Reconstruct wait intervals for queued jobs as the complement of v_job_holds inside each raw hold span.
waiting_jobs AS (
  SELECT unit_id,
         gpus,
         timestampadd(SECOND, -CAST(counted_hold_s AS INT), hold_end) AS raw_start,
         hold_end                                                     AS raw_end
  FROM v_attributed
  WHERE workload = 'job' AND wait_s > 0 AND hold_end IS NOT NULL
),
wait_spans AS (
  SELECT w.unit_id, w.gpus,
         COALESCE(LAG(h.end_time) OVER (PARTITION BY w.unit_id ORDER BY h.start_time), w.raw_start) AS wait_start,
         h.start_time                                                                               AS wait_end
  FROM waiting_jobs w
  JOIN v_job_holds h ON h.unit_id = w.unit_id
  UNION ALL
  SELECT w.unit_id, MAX(w.gpus), MAX(h.end_time), MAX(w.raw_end)
  FROM waiting_jobs w
  JOIN v_job_holds h ON h.unit_id = w.unit_id
  GROUP BY w.unit_id
  UNION ALL
  SELECT w.unit_id, w.gpus, w.raw_start, w.raw_end
  FROM waiting_jobs w
  LEFT ANTI JOIN v_job_holds h ON h.unit_id = w.unit_id
),
wait_by_hour AS (
  SELECT h.hour_start_utc,
         SUM(x.gpus * GREATEST(TIMESTAMPDIFF(SECOND,
               GREATEST(x.wait_start, h.win_start),
               LEAST(x.wait_end, h.win_end)), 0)) / 3600.0 AS wait_gpu_hours,
         COUNT(DISTINCT x.unit_id)                                AS queued_jobs
  FROM (
    SELECT ws.unit_id, ws.gpus, ws.wait_start, ws.wait_end, hr
    FROM wait_spans ws
    LATERAL VIEW explode(sequence(date_trunc('HOUR', ws.wait_start),
                                  date_trunc('HOUR', ws.wait_end),
                                  INTERVAL 1 HOUR)) t AS hr
    WHERE ws.wait_end > ws.wait_start
  ) x
  JOIN hours h ON h.hour_start_utc = x.hr
  WHERE GREATEST(TIMESTAMPDIFF(SECOND,
          GREATEST(x.wait_start, h.win_start),
          LEAST(x.wait_end, h.win_end)), 0) > 0
  GROUP BY h.hour_start_utc
),
base AS (
  SELECT h.hour_start_utc,
         from_utc_timestamp(to_utc_timestamp(h.hour_start_utc, current_timezone()), 'America/New_York') AS ts_et,
         from_utc_timestamp(to_utc_timestamp(h.hour_start_utc, current_timezone()), 'Asia/Kolkata')     AS ts_ist,
         h.reserved_nodes,
         h.reserved_gpus,
         h.high_util_nodes,
         TIMESTAMPDIFF(SECOND, h.win_start, h.win_end) / 60.0                                           AS hour_minutes,
         h.reserved_gpus * TIMESTAMPDIFF(SECOND, h.win_start, h.win_end) / 3600.0                       AS reservation_gpu_hours,
         COALESCE(u.used_gpu_hours, 0.0)                                                                AS used_gpu_hours,
         COALESCE(u.job_gpu_hours, 0.0)                                                                 AS job_gpu_hours,
         COALESCE(u.notebook_gpu_hours, 0.0)                                                            AS notebook_gpu_hours,
         COALESCE(s.peak_nodes_held, 0)                                                                 AS peak_nodes_held,
         COALESCE(s.peak_job_nodes, 0)                                                                  AS peak_job_nodes,
         COALESCE(s.peak_nb_nodes, 0)                                                                   AS peak_nb_nodes,
         COALESCE(s.minutes_at_capacity, 0.0)                                                           AS minutes_at_capacity,
         COALESCE(s.minutes_high_utilization, 0.0)                                                      AS minutes_high_utilization,
         COALESCE(s.avg_used_nodes, 0.0)                                                                AS avg_used_nodes,
         COALESCE(s.avg_job_nodes, 0.0)                                                                 AS avg_job_nodes,
         COALESCE(s.avg_nb_nodes, 0.0)                                                                  AS avg_nb_nodes,
         COALESCE(wb.wait_gpu_hours, 0.0)                                                               AS wait_gpu_hours,
         COALESCE(wb.queued_jobs, 0)                                                                    AS queued_jobs
  FROM hours h
  LEFT JOIN hourly_sweep s USING (hour_start_utc)
  LEFT JOIN usage_by_hour u USING (hour_start_utc)
  LEFT JOIN wait_by_hour wb USING (hour_start_utc)
)
SELECT
  hour_start_utc,
  CAST(ts_et AS TIMESTAMP_NTZ)                                                                          AS hour_start_et,
  to_date(ts_et)                                                                                        AS day_et,
  CAST(date_trunc('WEEK', ts_et) AS DATE)                                                               AS week_et,
  CAST(date_trunc('MONTH', ts_et) AS DATE)                                                              AS month_et,
  hour(ts_et)                                                                                           AS hour_of_day_et,
  CASE
    WHEN hour(ts_et) BETWEEN 6 AND 11  THEN 'Morning (06-12 ET)'
    WHEN hour(ts_et) BETWEEN 12 AND 17 THEN 'Afternoon (12-18 ET)'
    WHEN hour(ts_et) BETWEEN 18 AND 21 THEN 'Evening (18-22 ET)'
    ELSE                                    'Overnight (22-06 ET)'
  END                                                                                                   AS time_band_et,
  date_format(ts_et, 'EEE')                                                                             AS day_of_week_et,
  ((dayofweek(ts_et) + 5) % 7) + 1                                                                      AS day_of_week_num_et,
  dayofweek(ts_et) IN (1, 7)                                                                            AS is_weekend_et,
  hour(ts_ist)                                                                                          AS hour_of_day_ist,
  CASE
    WHEN hour(ts_ist) BETWEEN 6 AND 11  THEN 'Morning (06-12 IST)'
    WHEN hour(ts_ist) BETWEEN 12 AND 17 THEN 'Afternoon (12-18 IST)'
    WHEN hour(ts_ist) BETWEEN 18 AND 21 THEN 'Evening (18-22 IST)'
    ELSE                                     'Overnight (22-06 IST)'
  END                                                                                                   AS time_band_ist,
  reserved_nodes,
  reserved_gpus,
  hour_minutes,
  ROUND(reservation_gpu_hours, 4)                                                                       AS reservation_gpu_hours,
  ROUND(used_gpu_hours, 4)                                                                              AS used_gpu_hours,
  ROUND(job_gpu_hours, 4)                                                                               AS job_gpu_hours,
  ROUND(notebook_gpu_hours, 4)                                                                          AS notebook_gpu_hours,
  ROUND(GREATEST(reservation_gpu_hours - used_gpu_hours, 0.0), 4)                                       AS unused_gpu_hours,
  ROUND(avg_used_nodes, 3)                                                                              AS avg_used_nodes,
  ROUND(avg_job_nodes, 3)                                                                               AS avg_job_nodes,
  ROUND(avg_nb_nodes, 3)                                                                                AS avg_nb_nodes,
  ROUND(GREATEST(reserved_nodes - avg_used_nodes, 0.0), 3)                                              AS avg_spare_nodes,
  peak_nodes_held,
  peak_job_nodes,
  peak_nb_nodes,
  GREATEST(reserved_nodes - peak_nodes_held, 0)                                                         AS min_spare_nodes,
  ROUND(minutes_at_capacity, 2)                                                                         AS minutes_at_capacity,
  ROUND(minutes_high_utilization, 2)                                                                    AS minutes_high_utilization,
  CASE
    WHEN peak_nodes_held >= reserved_nodes              THEN 'At Capacity (100%)'
    WHEN peak_nodes_held >= high_util_nodes             THEN 'High (80-99%)'
    WHEN peak_nodes_held >= CEIL(reserved_nodes * 0.5)  THEN 'Moderate (50-79%)'
    ELSE                                                     'Low (<50%)'
  END                                                                                                   AS congestion_tier,
  peak_nodes_held >= reserved_nodes                                                                     AS hit_full_capacity,
  peak_nodes_held >= high_util_nodes                                                                    AS is_congested_hour,
  ROUND(wait_gpu_hours, 4)                                                                              AS wait_gpu_hours,
  queued_jobs,
  wait_gpu_hours > 0                                                                                    AS had_queue_wait,
  ROUND(IF(peak_nodes_held >= high_util_nodes, job_gpu_hours, 0.0), 4)                                  AS shiftable_job_gpu_hours
FROM base;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## G2 · g_workloads
-- MAGIC One row per attributed workload unit (a reserved job run or a reserved notebook hold share) from `v_attributed`.
-- MAGIC Includes node size and duration buckets, US Eastern and India Standard Time kick-off columns, modeled admission
-- MAGIC wait (`wait_minutes`, `was_queued`), overnight overlap, and congested-window overlap (`is_shiftable_candidate`).

-- COMMAND ----------

-- DBTITLE 1,G2 · g_workloads
CREATE OR REPLACE TABLE g_workloads AS
WITH p AS (
  SELECT nb_gpus, dbus_per_gpu_hour FROM v_params
),
puc AS (
  SELECT policy_id, MIN(use_case_name) AS use_case, COUNT(DISTINCT use_case_name) AS use_cases
  FROM v_policy_use_cases GROUP BY 1
),
uuc AS (
  SELECT identity_key,
         COALESCE(MIN(IF(tagged, use_case_name, NULL)), MIN(use_case_name))                                 AS use_case,
         COALESCE(NULLIF(COUNT(DISTINCT IF(tagged, use_case_name, NULL)), 0), COUNT(DISTINCT use_case_name)) AS use_cases
  FROM (
    SELECT t.identity_key, t.use_case_name,
           t.use_case_name IN (SELECT use_case_name FROM v_policy_use_cases) AS tagged
    FROM v_user_teams t
  )
  GROUP BY 1
),
-- Per-unit overlap with congested hours and US Eastern overnight hours (22:00-06:00 ET).
-- Collapse to distinct (workload, unit_id, start_time, end_time) first so shared notebook holds never fan out.
unit_spans AS (
  SELECT DISTINCT workload, unit_id, start_time, end_time
  FROM v_unit_intervals
),
unit_hour_flags AS (
  SELECT x.workload,
         x.unit_id,
         SUM(IF(h.is_congested_hour,
                GREATEST(TIMESTAMPDIFF(SECOND,
                  GREATEST(x.start_time, x.hr),
                  LEAST(x.end_time, timestampadd(HOUR, 1, x.hr))), 0),
                0))
           / NULLIF(SUM(GREATEST(TIMESTAMPDIFF(SECOND,
                  GREATEST(x.start_time, x.hr),
                  LEAST(x.end_time, timestampadd(HOUR, 1, x.hr))), 0)), 0)      AS congested_fraction,
         MAX(IF(h.is_congested_hour, 1, 0)) = 1                               AS ran_during_congested_hour,
         MAX(IF(h.time_band_et = 'Overnight (22-06 ET)', 1, 0)) = 1           AS ran_overnight_et
  FROM (
    SELECT u.workload, u.unit_id, u.start_time, u.end_time, hr
    FROM unit_spans u
    LATERAL VIEW explode(sequence(date_trunc('HOUR', u.start_time),
                                  date_trunc('HOUR', u.end_time),
                                  INTERVAL 1 HOUR)) t AS hr
  ) x
  JOIN g_pool_hourly h ON h.hour_start_utc = x.hr
  WHERE GREATEST(TIMESTAMPDIFF(SECOND,
          GREATEST(x.start_time, x.hr),
          LEAST(x.end_time, timestampadd(HOUR, 1, x.hr))), 0) > 0
  GROUP BY 1, 2
),
base AS (
  SELECT a.workload,
         a.unit_id,
         a.workload_key,
         COALESCE(a.team, '(no team)')                                                                      AS team,
         a.team_basis,
         COALESCE(CASE WHEN puc.use_cases = 1 THEN puc.use_case
                       WHEN uuc.use_cases = 1 THEN uuc.use_case END, '(no use case)')                       AS use_case,
         CASE WHEN puc.use_cases = 1     THEN 'policy use case'
              WHEN uuc.use_cases = 1     THEN 'only use case of user'
              WHEN uuc.use_cases > 1     THEN 'user in several use cases'
              WHEN a.identity IS NULL    THEN 'no identity'
              ELSE                            'user not in sheet' END                                       AS use_case_basis,
         COALESCE(a.policy_id, '(none found)')                                                              AS policy_id,
         COALESCE(lower(trim(a.identity)), '(unknown)')                                                     AS identity,
         a.gpus,
         a.gpus / p.nb_gpus                                                                                 AS nodes,
         CAST(CEIL(ROUND(a.gpus / p.nb_gpus, 6)) AS INT)                                                    AS whole_nodes,
         a.hold_s / 3600.0                                                                                  AS hold_hours,
         a.counted_hold_s / 3600.0                                                                          AS counted_hours,
         a.wait_s / 60.0                                                                                    AS wait_minutes,
         a.wait_s / 3600.0                                                                                  AS wait_hours,
         (a.hold_s * a.gpus) / 3600.0                                                                       AS gpu_hours,
         (a.wait_s * a.gpus) / 3600.0                                                                       AS wait_gpu_hours,
         (a.hold_s * a.gpus) / 3600.0 * p.dbus_per_gpu_hour                                                 AS dbus,
         a.start_time                                                                                       AS start_time_utc,
         a.hold_end                                                                                         AS end_time_utc,
         from_utc_timestamp(to_utc_timestamp(a.start_time, current_timezone()), 'America/New_York')         AS ts_et,
         from_utc_timestamp(to_utc_timestamp(a.start_time, current_timezone()), 'Asia/Kolkata')             AS ts_ist,
         a.wait_s > 0                                                                                       AS was_queued,
         ((a.hold_s * a.gpus) / 3600.0) * COALESCE(f.congested_fraction, 0.0)                               AS congested_gpu_hours,
         COALESCE(f.ran_during_congested_hour, false)                                                      AS ran_during_congested_hour,
         COALESCE(f.ran_overnight_et, false)                                                                AS ran_overnight_et
  FROM v_attributed a
  CROSS JOIN p
  LEFT JOIN puc ON puc.policy_id = a.policy_id
  LEFT JOIN uuc ON uuc.identity_key = lower(trim(a.identity))
  LEFT JOIN unit_hour_flags f
    ON f.workload = a.workload
   AND f.unit_id = a.unit_id
  WHERE (a.hold_s > 0 OR a.wait_s > 0) AND a.hold_end IS NOT NULL
)
SELECT
  workload,
  unit_id,
  workload_key,
  team,
  team_basis,
  use_case,
  use_case_basis,
  policy_id,
  identity,
  gpus,
  ROUND(nodes, 4)                                                                                           AS nodes,
  whole_nodes,
  CASE
    WHEN whole_nodes <= 1 THEN '1 node (8 GPUs)'
    WHEN whole_nodes = 2  THEN '2 nodes (16 GPUs)'
    WHEN whole_nodes <= 4 THEN '3-4 nodes (24-32 GPUs)'
    WHEN whole_nodes <= 8 THEN '5-8 nodes (40-64 GPUs)'
    ELSE                       '9+ nodes (72+ GPUs)'
  END                                                                                                       AS size_bucket,
  CASE
    WHEN whole_nodes <= 1 THEN 1
    WHEN whole_nodes = 2  THEN 2
    WHEN whole_nodes <= 4 THEN 3
    WHEN whole_nodes <= 8 THEN 4
    ELSE                       5
  END                                                                                                       AS size_bucket_order,
  ROUND(hold_hours, 4)                                                                                      AS hold_hours,
  ROUND(counted_hours, 4)                                                                                   AS counted_hours,
  ROUND(wait_minutes, 2)                                                                                    AS wait_minutes,
  ROUND(wait_hours, 4)                                                                                      AS wait_hours,
  ROUND(gpu_hours, 4)                                                                                       AS gpu_hours,
  ROUND(wait_gpu_hours, 4)                                                                                  AS wait_gpu_hours,
  ROUND(dbus, 2)                                                                                            AS dbus,
  CASE
    WHEN hold_hours < 0.25 THEN '< 15m'
    WHEN hold_hours < 1.0  THEN '15m - 1h'
    WHEN hold_hours < 4.0  THEN '1h - 4h'
    WHEN hold_hours < 12.0 THEN '4h - 12h'
    WHEN hold_hours < 24.0 THEN '12h - 24h'
    ELSE                        '24h+'
  END                                                                                                       AS duration_bucket,
  CASE
    WHEN hold_hours < 0.25 THEN 1
    WHEN hold_hours < 1.0  THEN 2
    WHEN hold_hours < 4.0  THEN 3
    WHEN hold_hours < 12.0 THEN 4
    WHEN hold_hours < 24.0 THEN 5
    ELSE                        6
  END                                                                                                       AS duration_bucket_order,
  start_time_utc,
  end_time_utc,
  CAST(ts_et AS TIMESTAMP_NTZ)                                                                              AS start_time_et,
  to_date(ts_et)                                                                                            AS start_day_et,
  CAST(date_trunc('MONTH', ts_et) AS DATE)                                                                  AS start_month_et,
  hour(ts_et)                                                                                               AS start_hour_et,
  CASE
    WHEN hour(ts_et) BETWEEN 6 AND 11  THEN 'Morning (06-12 ET)'
    WHEN hour(ts_et) BETWEEN 12 AND 17 THEN 'Afternoon (12-18 ET)'
    WHEN hour(ts_et) BETWEEN 18 AND 21 THEN 'Evening (18-22 ET)'
    ELSE                                    'Overnight (22-06 ET)'
  END                                                                                                       AS start_time_band_et,
  date_format(ts_et, 'EEE')                                                                                 AS start_day_of_week_et,
  dayofweek(ts_et) IN (1, 7)                                                                                AS is_weekend_et,
  hour(ts_ist)                                                                                              AS start_hour_ist,
  CASE
    WHEN hour(ts_ist) BETWEEN 6 AND 11  THEN 'Morning (06-12 IST)'
    WHEN hour(ts_ist) BETWEEN 12 AND 17 THEN 'Afternoon (12-18 IST)'
    WHEN hour(ts_ist) BETWEEN 18 AND 21 THEN 'Evening (18-22 IST)'
    ELSE                                     'Overnight (22-06 IST)'
  END                                                                                                       AS start_time_band_ist,
  ran_overnight_et,
  was_queued,
  ran_during_congested_hour,
  ROUND(congested_gpu_hours, 4)                                                                             AS congested_gpu_hours,
  (workload = 'job' AND congested_gpu_hours > 0)                                                            AS is_shiftable_candidate
FROM base;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## G3 · g_usage_hourly
-- MAGIC One row per hour, workload type, team, use case, policy, and user. Splits each interval in `v_unit_intervals`
-- MAGIC across the hours it spans and joins `g_pool_hourly` so every usage row carries US Eastern and India Standard
-- MAGIC Time calendar columns and the pool congestion tier for that hour.

-- COMMAND ----------

-- DBTITLE 1,G3 · g_usage_hourly
CREATE OR REPLACE TABLE g_usage_hourly AS
WITH p AS (
  SELECT since, until, nb_gpus, dbus_per_gpu_hour FROM v_params
),
parts AS (
  SELECT hr                                                       AS hour_start_utc,
         i.workload,
         COALESCE(i.team, '(no team)')                            AS team,
         i.team_basis,
         COALESCE(i.use_case, '(no use case)')                    AS use_case,
         i.use_case_basis,
         COALESCE(i.policy_id, '(none found)')                    AS policy_id,
         COALESCE(lower(trim(i.identity)), '(unknown)')           AS identity,
         SUM(i.nodes * GREATEST(TIMESTAMPDIFF(SECOND,
               GREATEST(i.start_time, GREATEST(hr, p.since)),
               LEAST(i.end_time, LEAST(timestampadd(HOUR, 1, hr), p.until))), 0)) / 3600.0 AS node_hours
  FROM v_unit_intervals i
  CROSS JOIN p
  LATERAL VIEW explode(sequence(date_trunc('HOUR', i.start_time),
                                date_trunc('HOUR', i.end_time),
                                INTERVAL 1 HOUR)) t AS hr
  WHERE GREATEST(TIMESTAMPDIFF(SECOND,
          GREATEST(i.start_time, GREATEST(hr, p.since)),
          LEAST(i.end_time, LEAST(timestampadd(HOUR, 1, hr), p.until))), 0) > 0
  GROUP BY 1, 2, 3, 4, 5, 6, 7, 8
)
SELECT
  h.hour_start_utc,
  h.hour_start_et,
  h.day_et,
  h.week_et,
  h.month_et,
  h.hour_of_day_et,
  h.time_band_et,
  h.day_of_week_et,
  h.day_of_week_num_et,
  h.is_weekend_et,
  h.hour_of_day_ist,
  h.time_band_ist,
  h.congestion_tier,
  h.hit_full_capacity,
  h.is_congested_hour,
  x.workload,
  x.team,
  x.team_basis,
  x.use_case,
  x.use_case_basis,
  x.policy_id,
  x.identity,
  ROUND(x.node_hours * p.nb_gpus, 4)                                                      AS gpu_hours,
  ROUND(x.node_hours, 4)                                                                  AS node_hours,
  ROUND(x.node_hours * p.nb_gpus * p.dbus_per_gpu_hour, 2)                                AS dbus,
  ROUND(IF(h.is_congested_hour, x.node_hours * p.nb_gpus, 0.0), 4)                        AS congested_gpu_hours,
  ROUND(IF(NOT h.is_congested_hour, x.node_hours * p.nb_gpus, 0.0), 4)                    AS off_peak_gpu_hours,
  ROUND(IF(h.hit_full_capacity, x.node_hours * p.nb_gpus, 0.0), 4)                        AS full_capacity_gpu_hours
FROM parts x
JOIN g_pool_hourly h USING (hour_start_utc)
CROSS JOIN p;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## G4 · g_daily_peaks
-- MAGIC View over `v_daily_peaks` and `v_params`. Reports the peak concurrent nodes held at one moment per day for the
-- MAGIC whole pool (`dim = 'pool'`), by workload (`'workload'`), by team (`'team'`), by use case (`'use_case'`), and by
-- MAGIC user (`'identity'`). Peak counts are maximums and are never summed across days or dimensions.

-- COMMAND ----------

-- DBTITLE 1,G4 · g_daily_peaks
CREATE OR REPLACE VIEW g_daily_peaks (
  day COMMENT 'Calendar day of the peak measurement.',
  dim COMMENT 'Grouping dimension: pool, workload, team, use_case, or identity.',
  key COMMENT 'Entity name within dim (all for pool, job or notebook for workload, or team/use case/user).',
  peak_nodes COMMENT 'Maximum concurrent whole nodes held at a single instant on this day. Use MAX, never SUM.',
  peak_at_utc COMMENT 'UTC timestamp when peak_nodes was reached.',
  peak_at_et COMMENT 'US Eastern timestamp when peak_nodes was reached.',
  reserved_nodes COMMENT 'Total reserved nodes in the flat pool (20 nodes of 8 GPUs).',
  peak_share_of_pool_pct COMMENT 'Peak concurrent nodes as a percentage of reserved_nodes (0 to 100).'
)
COMMENT 'Daily peak concurrent GPU nodes held at one moment for the pool, workloads, teams, use cases, and users.'
AS
SELECT
  k.day                                                                                                       AS day,
  k.dim                                                                                                       AS dim,
  k.key                                                                                                       AS key,
  k.peak_nodes                                                                                                AS peak_nodes,
  k.peak_at                                                                                                   AS peak_at_utc,
  CAST(from_utc_timestamp(to_utc_timestamp(k.peak_at, current_timezone()), 'America/New_York') AS TIMESTAMP_NTZ) AS peak_at_et,
  CAST(p.reserved_gpus / p.nb_gpus AS INT)                                                                    AS reserved_nodes,
  ROUND(100.0 * k.peak_nodes / (p.reserved_gpus / p.nb_gpus), 1)                                              AS peak_share_of_pool_pct
FROM v_daily_peaks k
CROSS JOIN v_params p;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## G5 · mv_gpu_workloads (Unity Catalog Metric View)
-- MAGIC Governed metrics over `g_workloads`. Use this Metric View for largest jobs by team, workload size and duration
-- MAGIC distributions, kick-off timing (US Eastern and IST), modeled admission wait, and shiftable batch candidates.

-- COMMAND ----------

-- DBTITLE 1,G5 · mv_gpu_workloads
EXECUTE IMMEDIATE CONCAT(
  'CREATE OR REPLACE VIEW mv_gpu_workloads WITH METRICS LANGUAGE YAML AS $$\n',
  'version: 1.1\n',
  'source: ', current_catalog(), '.', current_schema(), '.g_workloads\n',
  'comment: "Workload-level metrics for reserved AIR GPU jobs and interactive notebook holds. Covers workload sizing, durations, kick-off timing in US Eastern and India Standard Time, modeled admission wait, and congested-window shiftability."\n',
  'dimensions:\n',
  '  - name: workload\n',
  '    expr: workload\n',
  '    display_name: "Workload Type"\n',
  '    comment: "Workload kind: job (scheduled or submitted batch AIR task) or notebook (interactive AIR session hold)."\n',
  '    synonyms: ["workload type", "job vs notebook", "compute type"]\n',
  '  - name: team\n',
  '    expr: team\n',
  '    display_name: "Team"\n',
  '    comment: "Attributed team name from the policy use case or user membership sheet, or (no team) if unattributed."\n',
  '    synonyms: ["group", "org", "department"]\n',
  '  - name: team_basis\n',
  '    expr: team_basis\n',
  '    display_name: "Team Attribution Basis"\n',
  '    comment: "How team was resolved: policy use case, only team of user, user in several teams, user not in sheet, or no identity."\n',
  '    synonyms: ["attribution confidence", "team confidence"]\n',
  '  - name: use_case\n',
  '    expr: use_case\n',
  '    display_name: "Use Case"\n',
  '    comment: "Attributed business use case or project name, or (no use case) if unresolved."\n',
  '    synonyms: ["project", "initiative", "workload use case"]\n',
  '  - name: use_case_basis\n',
  '    expr: use_case_basis\n',
  '    display_name: "Use Case Attribution Basis"\n',
  '    comment: "How use_case was resolved for this workload."\n',
  '  - name: policy_id\n',
  '    expr: policy_id\n',
  '    display_name: "Usage Policy ID"\n',
  '    comment: "Databricks usage policy ID linked to the workload, or (none found)."\n',
  '    synonyms: ["usage policy", "chargeback policy", "budget policy"]\n',
  '  - name: identity\n',
  '    expr: identity\n',
  '    display_name: "User Identity"\n',
  '    comment: "Job run-as identity or notebook user (lowercased), or (unknown)."\n',
  '    synonyms: ["user", "owner", "run as", "individual"]\n',
  '  - name: unit_id\n',
  '    expr: unit_id\n',
  '    display_name: "Workload Unit ID"\n',
  '    comment: "Job run ID or notebook session hold identifier (session_id#island)."\n',
  '    synonyms: ["run id", "session hold id"]\n',
  '  - name: workload_key\n',
  '    expr: workload_key\n',
  '    display_name: "Job or Notebook ID"\n',
  '    comment: "Databricks job ID (or run ID for submitRun) or notebook ID."\n',
  '    synonyms: ["job id", "notebook id"]\n',
  '  - name: size_bucket\n',
  '    expr: size_bucket\n',
  '    display_name: "Node Size Bucket"\n',
  '    comment: "Workload node count bucket: 1 node (8 GPUs), 2 nodes (16 GPUs), 3-4 nodes (24-32 GPUs), 5-8 nodes (40-64 GPUs), or 9+ nodes (72+ GPUs)."\n',
  '    synonyms: ["workload size", "job size", "node bucket", "cluster size"]\n',
  '  - name: size_bucket_order\n',
  '    expr: size_bucket_order\n',
  '    display_name: "Size Bucket Sort Order"\n',
  '    comment: "Numeric sort order 1 to 5 for size_bucket."\n',
  '  - name: duration_bucket\n',
  '    expr: duration_bucket\n',
  '    display_name: "Duration Bucket"\n',
  '    comment: "Active hold duration bucket: < 15m, 15m - 1h, 1h - 4h, 4h - 12h, 12h - 24h, or 24h+."\n',
  '    synonyms: ["runtime bucket", "length bucket", "duration range"]\n',
  '  - name: duration_bucket_order\n',
  '    expr: duration_bucket_order\n',
  '    display_name: "Duration Bucket Sort Order"\n',
  '    comment: "Numeric sort order 1 to 6 for duration_bucket."\n',
  '  - name: start_time_et\n',
  '    expr: start_time_et\n',
  '    display_name: "Start Time (ET)"\n',
  '    comment: "Workload start timestamp in US Eastern (America/New_York)."\n',
  '  - name: start_day_et\n',
  '    expr: start_day_et\n',
  '    display_name: "Start Date (ET)"\n',
  '    comment: "Calendar date the workload started in US Eastern."\n',
  '    synonyms: ["date", "start date"]\n',
  '  - name: start_month_et\n',
  '    expr: start_month_et\n',
  '    display_name: "Start Month (ET)"\n',
  '    comment: "Calendar month the workload started in US Eastern."\n',
  '    synonyms: ["month"]\n',
  '  - name: start_hour_et\n',
  '    expr: start_hour_et\n',
  '    display_name: "Start Hour (ET)"\n',
  '    comment: "Hour of day (0 to 23) when the workload started in US Eastern."\n',
  '    synonyms: ["kickoff hour", "launch hour"]\n',
  '  - name: start_time_band_et\n',
  '    expr: start_time_band_et\n',
  '    display_name: "Start Time Band (ET)"\n',
  '    comment: "Kick-off window in US Eastern: Morning (06-12 ET), Afternoon (12-18 ET), Evening (18-22 ET), or Overnight (22-06 ET)."\n',
  '    synonyms: ["kickoff window", "start window", "time of day started"]\n',
  '  - name: start_day_of_week_et\n',
  '    expr: start_day_of_week_et\n',
  '    display_name: "Start Day of Week (ET)"\n',
  '    comment: "Day of week (Mon to Sun) when the workload started in US Eastern."\n',
  '  - name: is_weekend_et\n',
  '    expr: is_weekend_et\n',
  '    display_name: "Started on Weekend (ET)"\n',
  '    comment: "True when the workload started on Saturday or Sunday in US Eastern."\n',
  '  - name: start_hour_ist\n',
  '    expr: start_hour_ist\n',
  '    display_name: "Start Hour (IST)"\n',
  '    comment: "Hour of day (0 to 23) when the workload started in India Standard Time (Asia/Kolkata)."\n',
  '  - name: start_time_band_ist\n',
  '    expr: start_time_band_ist\n',
  '    display_name: "Start Time Band (IST)"\n',
  '    comment: "Kick-off window in India Standard Time. Useful because some teams work in India hours."\n',
  '    synonyms: ["india start window", "ist time band"]\n',
  '  - name: ran_overnight_et\n',
  '    expr: ran_overnight_et\n',
  '    display_name: "Ran Overnight (ET)"\n',
  '    comment: "True when the workload held GPUs during any hour between 22:00 and 06:00 US Eastern."\n',
  '    synonyms: ["overnight run", "overnight"]\n',
  '  - name: was_queued\n',
  '    expr: was_queued\n',
  '    display_name: "Experienced Admission Wait"\n',
  '    comment: "True when modeled wait_s > 0 because pool demand exceeded the 20-node reservation."\n',
  '    synonyms: ["queued", "waited for capacity"]\n',
  '  - name: ran_during_congested_hour\n',
  '    expr: ran_during_congested_hour\n',
  '    display_name: "Ran During Congested Hour"\n',
  '    comment: "True when the workload held GPUs during an hour where pool peak utilization reached at least 80%."\n',
  '  - name: is_shiftable_candidate\n',
  '    expr: is_shiftable_candidate\n',
  '    display_name: "Shiftable Batch Candidate"\n',
  '    comment: "True for batch jobs (not interactive notebooks) that consumed GPUs during congested hours (>=80% pool peak)."\n',
  '    synonyms: ["shiftable", "deferrable batch job"]\n',
  'measures:\n',
  '  - name: workload_count\n',
  '    expr: COUNT(1)\n',
  '    display_name: "Workload Count"\n',
  '    comment: "Number of attributed workload units (job runs or notebook hold shares)."\n',
  '    synonyms: ["runs", "job count", "session count"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: exact, places: 0 }\n',
  '  - name: distinct_users\n',
  '    expr: COUNT(DISTINCT identity)\n',
  '    display_name: "Distinct Users"\n',
  '    comment: "Distinct user or run-as identities."\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: exact, places: 0 }\n',
  '  - name: gpu_hours\n',
  '    expr: SUM(gpu_hours)\n',
  '    display_name: "GPU-Hours"\n',
  '    comment: "Total active reserved GPU-hours held on nodes (excludes modeled admission wait)."\n',
  '    synonyms: ["total gpu hours", "usage", "consumption"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: dbus\n',
  '    expr: SUM(dbus)\n',
  '    display_name: "DBUs"\n',
  '    comment: "Attributed DBUs computed as gpu_hours multiplied by dbus_per_gpu_hour."\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: avg_nodes\n',
  '    expr: AVG(nodes)\n',
  '    display_name: "Average Nodes per Workload"\n',
  '    comment: "Mean node count per workload unit (1 node = 8 H100 GPUs)."\n',
  '    synonyms: ["average job size", "mean nodes"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 2 }\n',
  '  - name: max_nodes\n',
  '    expr: MAX(whole_nodes)\n',
  '    display_name: "Largest Workload (Nodes)"\n',
  '    comment: "Maximum whole nodes requested by a single workload unit (1 node = 8 GPUs)."\n',
  '    synonyms: ["largest job", "max job size", "biggest job", "max cluster size"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: exact, places: 0 }\n',
  '  - name: large_workload_count\n',
  '    expr: COUNT(1) FILTER (WHERE whole_nodes >= 4)\n',
  '    display_name: "Large Workloads (4+ Nodes)"\n',
  '    comment: "Count of workloads using 4 or more nodes (32+ GPUs)."\n',
  '    synonyms: ["large jobs", "multi-node jobs"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: exact, places: 0 }\n',
  '  - name: large_workload_gpu_hours\n',
  '    expr: SUM(gpu_hours) FILTER (WHERE whole_nodes >= 4)\n',
  '    display_name: "Large Workload GPU-Hours (4+ Nodes)"\n',
  '    comment: "GPU-hours consumed by workloads using 4 or more nodes (32+ GPUs)."\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: avg_duration_hours\n',
  '    expr: AVG(hold_hours)\n',
  '    display_name: "Average Duration (Hours)"\n',
  '    comment: "Mean active node hold duration in hours."\n',
  '    synonyms: ["average runtime", "mean duration"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 2 }\n',
  '  - name: p50_duration_hours\n',
  '    expr: APPROX_PERCENTILE(hold_hours, 0.5)\n',
  '    display_name: "Median Duration (Hours)"\n',
  '    comment: "Approximate 50th percentile active hold duration in hours."\n',
  '    synonyms: ["median runtime", "p50 duration"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 2 }\n',
  '  - name: p95_duration_hours\n',
  '    expr: APPROX_PERCENTILE(hold_hours, 0.95)\n',
  '    display_name: "P95 Duration (Hours)"\n',
  '    comment: "Approximate 95th percentile active hold duration in hours."\n',
  '    synonyms: ["95th percentile runtime", "tail duration"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 2 }\n',
  '  - name: max_duration_hours\n',
  '    expr: MAX(hold_hours)\n',
  '    display_name: "Longest Duration (Hours)"\n',
  '    comment: "Maximum active hold duration of a single workload unit in hours."\n',
  '    synonyms: ["longest job", "max runtime"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 2 }\n',
  '  - name: max_gpu_hours_single_workload\n',
  '    expr: MAX(gpu_hours)\n',
  '    display_name: "Largest Single Workload (GPU-Hours)"\n',
  '    comment: "Maximum GPU-hours consumed by a single workload unit (nodes x 8 GPUs x duration)."\n',
  '    synonyms: ["biggest job gpu hours", "largest single run"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: queued_workloads\n',
  '    expr: COUNT(1) FILTER (WHERE was_queued)\n',
  '    display_name: "Queued Workloads"\n',
  '    comment: "Number of job runs that experienced modeled admission wait while the pool was full."\n',
  '    synonyms: ["delayed jobs", "waiting jobs"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: exact, places: 0 }\n',
  '  - name: queued_rate_pct\n',
  '    expr: MEASURE(queued_workloads) / NULLIF(MEASURE(workload_count), 0)\n',
  '    display_name: "Queued Workload Rate"\n',
  '    comment: "Share of workloads that experienced modeled admission wait (0 to 1, formatted as percentage)."\n',
  '    synonyms: ["queue rate", "contention rate"]\n',
  '    format:\n',
  '      type: percentage\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: wait_minutes\n',
  '    expr: SUM(wait_minutes)\n',
  '    display_name: "Total Admission Wait (Minutes)"\n',
  '    comment: "Total modeled queue wait time in minutes removed from job holds when demand exceeded 20 nodes."\n',
  '    synonyms: ["queue time", "wait time", "admission delay"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: wait_gpu_hours\n',
  '    expr: SUM(wait_gpu_hours)\n',
  '    display_name: "Wait GPU-Hours"\n',
  '    comment: "Modeled GPU-hours spent waiting for free reserved nodes."\n',
  '    synonyms: ["queued gpu hours"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: avg_wait_minutes_when_queued\n',
  '    expr: AVG(wait_minutes) FILTER (WHERE was_queued)\n',
  '    display_name: "Average Wait When Queued (Minutes)"\n',
  '    comment: "Mean modeled admission wait in minutes among jobs that waited."\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: wait_to_run_ratio\n',
  '    expr: SUM(wait_hours) / NULLIF(SUM(hold_hours), 0)\n',
  '    display_name: "Wait-to-Run Ratio"\n',
  '    comment: "Ratio of modeled admission wait hours to active node hold hours."\n',
  '    synonyms: ["queue overhead", "scheduling delay ratio"]\n',
  '    format:\n',
  '      type: percentage\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: shiftable_workloads\n',
  '    expr: COUNT(1) FILTER (WHERE is_shiftable_candidate)\n',
  '    display_name: "Shiftable Batch Workloads"\n',
  '    comment: "Count of batch jobs that ran during congested hours (>=80% pool peak) and may be candidates for off-peak scheduling."\n',
  '    synonyms: ["deferrable jobs", "shiftable jobs"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: exact, places: 0 }\n',
  '  - name: shiftable_gpu_hours\n',
  '    expr: SUM(congested_gpu_hours) FILTER (WHERE is_shiftable_candidate)\n',
  '    display_name: "Shiftable Batch GPU-Hours"\n',
  '    comment: "Batch job GPU-hours executed during congested hours (>=80% pool peak)."\n',
  '    synonyms: ["deferrable gpu hours", "congested batch gpu hours"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '$$');

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## G6 · mv_pool_capacity_hourly (Unity Catalog Metric View)
-- MAGIC Governed hourly pool metrics over `g_pool_hourly`. Use this Metric View for how often the 20-node reservation is
-- MAGIC full or congested, spare headroom by hour or day of week, unused reservation capacity, and shiftable batch volume.

-- COMMAND ----------

-- DBTITLE 1,G6 · mv_pool_capacity_hourly
EXECUTE IMMEDIATE CONCAT(
  'CREATE OR REPLACE VIEW mv_pool_capacity_hourly WITH METRICS LANGUAGE YAML AS $$\n',
  'version: 1.1\n',
  'source: ', current_catalog(), '.', current_schema(), '.g_pool_hourly\n',
  'comment: "Hourly capacity, saturation, headroom, unused reservation, and queue-pressure metrics for the flat 20-node (160 GPU) reserved AIR pool. One row per hour from reservation start to until."\n',
  'dimensions:\n',
  '  - name: hour_start_et\n',
  '    expr: hour_start_et\n',
  '    display_name: "Hour Start (ET)"\n',
  '    comment: "Hour start timestamp in US Eastern (America/New_York)."\n',
  '  - name: day_et\n',
  '    expr: day_et\n',
  '    display_name: "Date (ET)"\n',
  '    comment: "Calendar date in US Eastern."\n',
  '    synonyms: ["date", "day"]\n',
  '  - name: week_et\n',
  '    expr: week_et\n',
  '    display_name: "Week (ET)"\n',
  '    comment: "Week start date (Monday) in US Eastern."\n',
  '    synonyms: ["week"]\n',
  '  - name: month_et\n',
  '    expr: month_et\n',
  '    display_name: "Month (ET)"\n',
  '    comment: "Calendar month in US Eastern."\n',
  '    synonyms: ["month"]\n',
  '  - name: hour_of_day_et\n',
  '    expr: hour_of_day_et\n',
  '    display_name: "Hour of Day (ET)"\n',
  '    comment: "Hour of day (0 to 23) in US Eastern."\n',
  '    synonyms: ["hour", "eastern hour"]\n',
  '  - name: time_band_et\n',
  '    expr: time_band_et\n',
  '    display_name: "Time Band (ET)"\n',
  '    comment: "US Eastern time window: Morning (06-12 ET), Afternoon (12-18 ET), Evening (18-22 ET), or Overnight (22-06 ET)."\n',
  '    synonyms: ["time of day", "eastern window", "daypart"]\n',
  '  - name: day_of_week_et\n',
  '    expr: day_of_week_et\n',
  '    display_name: "Day of Week (ET)"\n',
  '    comment: "Day of week (Mon to Sun) in US Eastern."\n',
  '    synonyms: ["weekday"]\n',
  '  - name: day_of_week_num_et\n',
  '    expr: day_of_week_num_et\n',
  '    display_name: "Day of Week Number (ET)"\n',
  '    comment: "Sort order for day_of_week_et: 1 = Mon through 7 = Sun."\n',
  '  - name: is_weekend_et\n',
  '    expr: is_weekend_et\n',
  '    display_name: "Weekend (ET)"\n',
  '    comment: "True on Saturday and Sunday in US Eastern."\n',
  '    synonyms: ["weekend vs weekday"]\n',
  '  - name: hour_of_day_ist\n',
  '    expr: hour_of_day_ist\n',
  '    display_name: "Hour of Day (IST)"\n',
  '    comment: "Hour of day (0 to 23) in India Standard Time (Asia/Kolkata)."\n',
  '  - name: time_band_ist\n',
  '    expr: time_band_ist\n',
  '    display_name: "Time Band (IST)"\n',
  '    comment: "India Standard Time window (Morning, Afternoon, Evening, Overnight IST)."\n',
  '    synonyms: ["india time band", "ist window"]\n',
  '  - name: congestion_tier\n',
  '    expr: congestion_tier\n',
  '    display_name: "Congestion Tier"\n',
  '    comment: "Peak utilization tier in the hour: At Capacity (100%), High (80-99%), Moderate (50-79%), or Low (<50%)."\n',
  '    synonyms: ["saturation tier", "utilization band", "load level"]\n',
  '  - name: hit_full_capacity\n',
  '    expr: hit_full_capacity\n',
  '    display_name: "Reached Full Capacity"\n',
  '    comment: "True when the pool held all 20 reserved nodes at least once during the hour."\n',
  '    synonyms: ["pool full", "saturated hour", "at cap"]\n',
  '  - name: is_congested_hour\n',
  '    expr: is_congested_hour\n',
  '    display_name: "Congested Hour (>=80%)"\n',
  '    comment: "True when peak concurrent nodes reached at least 80% of the reservation (16+ of 20 nodes)."\n',
  '    synonyms: ["high load hour", "busy hour"]\n',
  '  - name: had_queue_wait\n',
  '    expr: had_queue_wait\n',
  '    display_name: "Had Admission Wait"\n',
  '    comment: "True when at least one job waited for free reserved capacity during the hour."\n',
  '    synonyms: ["queued hour", "contention hour"]\n',
  'measures:\n',
  '  - name: total_hours\n',
  '    expr: COUNT(1)\n',
  '    display_name: "Total Hours"\n',
  '    comment: "Number of reservation hours in scope."\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: exact, places: 0 }\n',
  '  - name: hours_reaching_full_capacity\n',
  '    expr: COUNT(1) FILTER (WHERE hit_full_capacity)\n',
  '    display_name: "Hours Reaching Full Capacity"\n',
  '    comment: "Count of hours where the pool held all 20 reserved nodes at least once."\n',
  '    synonyms: ["full hours", "saturated hours", "hours at 100%"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: exact, places: 0 }\n',
  '  - name: pct_hours_reaching_full_capacity\n',
  '    expr: MEASURE(hours_reaching_full_capacity) / NULLIF(MEASURE(total_hours), 0)\n',
  '    display_name: "% of Hours Reaching Full Capacity"\n',
  '    comment: "Share of hours where the pool hit 20/20 nodes at least once (0 to 1, formatted as percentage)."\n',
  '    synonyms: ["full capacity frequency", "saturation rate"]\n',
  '    format:\n',
  '      type: percentage\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: hours_congested\n',
  '    expr: COUNT(1) FILTER (WHERE is_congested_hour)\n',
  '    display_name: "Congested Hours (>=80%)"\n',
  '    comment: "Count of hours where peak nodes reached at least 80% of the reservation (16+ nodes)."\n',
  '    synonyms: ["high utilization hours", "busy hours"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: exact, places: 0 }\n',
  '  - name: pct_hours_congested\n',
  '    expr: MEASURE(hours_congested) / NULLIF(MEASURE(total_hours), 0)\n',
  '    display_name: "% of Hours Congested (>=80%)"\n',
  '    comment: "Share of hours reaching at least 80% peak utilization (0 to 1, formatted as percentage)."\n',
  '    format:\n',
  '      type: percentage\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: hours_at_full_capacity_exact\n',
  '    expr: SUM(minutes_at_capacity) / 60.0\n',
  '    display_name: "Continuous Hours at Full Capacity"\n',
  '    comment: "Exact cumulative hours during which all 20 reserved nodes were simultaneously held."\n',
  '    synonyms: ["exact time at cap", "continuous full hours"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: pct_time_at_full_capacity\n',
  '    expr: SUM(minutes_at_capacity) / NULLIF(SUM(hour_minutes), 0)\n',
  '    display_name: "% of Time at Full Capacity"\n',
  '    comment: "Exact share of wall-clock time spent with all 20 reserved nodes held (0 to 1, formatted as percentage)."\n',
  '    synonyms: ["time at 100% capacity", "exact saturation share"]\n',
  '    format:\n',
  '      type: percentage\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: pct_time_congested\n',
  '    expr: SUM(minutes_high_utilization) / NULLIF(SUM(hour_minutes), 0)\n',
  '    display_name: "% of Time at High Utilization (>=80%)"\n',
  '    comment: "Exact share of wall-clock time with at least 80% of reserved nodes held (0 to 1, formatted as percentage)."\n',
  '    format:\n',
  '      type: percentage\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: hours_with_queue_wait\n',
  '    expr: COUNT(1) FILTER (WHERE had_queue_wait)\n',
  '    display_name: "Hours With Admission Wait"\n',
  '    comment: "Count of hours where at least one batch job waited for capacity."\n',
  '    synonyms: ["queued hours", "contention hours"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: exact, places: 0 }\n',
  '  - name: reservation_gpu_hours\n',
  '    expr: SUM(reservation_gpu_hours)\n',
  '    display_name: "Reserved GPU-Hours"\n',
  '    comment: "Flat billed reservation capacity in GPU-hours (160 GPUs per full hour)."\n',
  '    synonyms: ["billed capacity", "total capacity", "pool capacity"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: used_gpu_hours\n',
  '    expr: SUM(used_gpu_hours)\n',
  '    display_name: "Used GPU-Hours"\n',
  '    comment: "Total active reserved GPU-hours consumed by jobs and notebooks."\n',
  '    synonyms: ["utilized gpu hours", "active gpu hours"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: job_gpu_hours\n',
  '    expr: SUM(job_gpu_hours)\n',
  '    display_name: "Job GPU-Hours"\n',
  '    comment: "Active reserved GPU-hours consumed by batch jobs."\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: notebook_gpu_hours\n',
  '    expr: SUM(notebook_gpu_hours)\n',
  '    display_name: "Notebook GPU-Hours"\n',
  '    comment: "Active reserved GPU-hours consumed by interactive notebooks."\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: unused_gpu_hours\n',
  '    expr: SUM(unused_gpu_hours)\n',
  '    display_name: "Unused GPU-Hours"\n',
  '    comment: "Idle reserved GPU-hours available as spare headroom (reservation minus used)."\n',
  '    synonyms: ["idle capacity", "headroom gpu hours", "spare capacity", "slack"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: pool_utilization_pct\n',
  '    expr: MEASURE(used_gpu_hours) / NULLIF(MEASURE(reservation_gpu_hours), 0)\n',
  '    display_name: "Pool Utilization"\n',
  '    comment: "Share of the flat reservation actively used (0 to 1, formatted as percentage)."\n',
  '    synonyms: ["utilization", "occupancy rate", "pool utilization rate"]\n',
  '    format:\n',
  '      type: percentage\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: unused_capacity_pct\n',
  '    expr: MEASURE(unused_gpu_hours) / NULLIF(MEASURE(reservation_gpu_hours), 0)\n',
  '    display_name: "Unused Capacity Share"\n',
  '    comment: "Share of the flat reservation left idle (0 to 1, formatted as percentage)."\n',
  '    synonyms: ["idle rate", "headroom pct"]\n',
  '    format:\n',
  '      type: percentage\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: wait_gpu_hours\n',
  '    expr: SUM(wait_gpu_hours)\n',
  '    display_name: "Admission Wait GPU-Hours"\n',
  '    comment: "Modeled GPU-hours of batch job demand waiting for free reserved nodes."\n',
  '    synonyms: ["queue demand", "queued gpu hours"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: shiftable_job_gpu_hours\n',
  '    expr: SUM(shiftable_job_gpu_hours)\n',
  '    display_name: "Shiftable Batch GPU-Hours"\n',
  '    comment: "Batch job GPU-hours executed during congested hours (>=80% peak). Compare against off-peak unused_gpu_hours to assess shiftability."\n',
  '    synonyms: ["congested batch gpu hours", "deferrable batch capacity"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: avg_used_nodes\n',
  '    expr: AVG(avg_used_nodes)\n',
  '    display_name: "Average Active Nodes"\n',
  '    comment: "Mean concurrent nodes in use per hour (out of 20 reserved nodes)."\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 2 }\n',
  '  - name: avg_spare_nodes\n',
  '    expr: AVG(avg_spare_nodes)\n',
  '    display_name: "Average Spare Nodes"\n',
  '    comment: "Mean idle reserved nodes available per hour (headroom)."\n',
  '    synonyms: ["average headroom", "free nodes"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 2 }\n',
  '  - name: peak_nodes_held\n',
  '    expr: MAX(peak_nodes_held)\n',
  '    display_name: "Peak Concurrent Nodes"\n',
  '    comment: "Maximum concurrent whole nodes held at any instant in scope (capped at 20 reserved nodes)."\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: exact, places: 0 }\n',
  '  - name: reserved_nodes\n',
  '    expr: MAX(reserved_nodes)\n',
  '    display_name: "Reserved Nodes"\n',
  '    comment: "Total flat reserved nodes in the pool (20)."\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: exact, places: 0 }\n',
  '$$');

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## G7 · mv_gpu_usage_hourly (Unity Catalog Metric View)
-- MAGIC Governed hourly attribution metrics over `g_usage_hourly`. Use this Metric View for when teams occupy the pool
-- MAGIC (US Eastern and IST profiles), team and use-case capacity share, peak-window vs. off-peak footprint, and DBUs.

-- COMMAND ----------

-- DBTITLE 1,G7 · mv_gpu_usage_hourly
EXECUTE IMMEDIATE CONCAT(
  'CREATE OR REPLACE VIEW mv_gpu_usage_hourly WITH METRICS LANGUAGE YAML AS $$\n',
  'version: 1.1\n',
  'source: ', current_catalog(), '.', current_schema(), '.g_usage_hourly\n',
  'comment: "Hourly attributed GPU-hours, DBUs, time-of-day usage profiles (US Eastern and IST), and congested-window capacity footprint by team, use case, user, workload type, and usage policy."\n',
  'dimensions:\n',
  '  - name: hour_start_et\n',
  '    expr: hour_start_et\n',
  '    display_name: "Hour Start (ET)"\n',
  '    comment: "Hour start timestamp in US Eastern (America/New_York)."\n',
  '  - name: day_et\n',
  '    expr: day_et\n',
  '    display_name: "Date (ET)"\n',
  '    comment: "Calendar date in US Eastern."\n',
  '    synonyms: ["date", "day"]\n',
  '  - name: week_et\n',
  '    expr: week_et\n',
  '    display_name: "Week (ET)"\n',
  '    comment: "Week start date (Monday) in US Eastern."\n',
  '  - name: month_et\n',
  '    expr: month_et\n',
  '    display_name: "Month (ET)"\n',
  '    comment: "Calendar month in US Eastern."\n',
  '    synonyms: ["month"]\n',
  '  - name: hour_of_day_et\n',
  '    expr: hour_of_day_et\n',
  '    display_name: "Hour of Day (ET)"\n',
  '    comment: "Hour of day (0 to 23) in US Eastern when GPUs were actively held."\n',
  '    synonyms: ["hour", "eastern hour"]\n',
  '  - name: time_band_et\n',
  '    expr: time_band_et\n',
  '    display_name: "Time Band (ET)"\n',
  '    comment: "US Eastern active occupancy window: Morning (06-12 ET), Afternoon (12-18 ET), Evening (18-22 ET), or Overnight (22-06 ET)."\n',
  '    synonyms: ["time of day", "eastern window", "daypart"]\n',
  '  - name: day_of_week_et\n',
  '    expr: day_of_week_et\n',
  '    display_name: "Day of Week (ET)"\n',
  '    comment: "Day of week (Mon to Sun) in US Eastern."\n',
  '  - name: day_of_week_num_et\n',
  '    expr: day_of_week_num_et\n',
  '    display_name: "Day of Week Number (ET)"\n',
  '    comment: "Sort order for day_of_week_et: 1 = Mon through 7 = Sun."\n',
  '  - name: is_weekend_et\n',
  '    expr: is_weekend_et\n',
  '    display_name: "Weekend (ET)"\n',
  '    comment: "True on Saturday and Sunday in US Eastern."\n',
  '  - name: hour_of_day_ist\n',
  '    expr: hour_of_day_ist\n',
  '    display_name: "Hour of Day (IST)"\n',
  '    comment: "Hour of day (0 to 23) in India Standard Time (Asia/Kolkata)."\n',
  '  - name: time_band_ist\n',
  '    expr: time_band_ist\n',
  '    display_name: "Time Band (IST)"\n',
  '    comment: "India Standard Time occupancy window. Helps distinguish India daytime work from US overnight batch runs."\n',
  '    synonyms: ["india time band", "ist window"]\n',
  '  - name: congestion_tier\n',
  '    expr: congestion_tier\n',
  '    display_name: "Pool Congestion Tier"\n',
  '    comment: "Pool peak utilization tier during that hour: At Capacity (100%), High (80-99%), Moderate (50-79%), or Low (<50%)."\n',
  '    synonyms: ["saturation tier", "load level"]\n',
  '  - name: hit_full_capacity\n',
  '    expr: hit_full_capacity\n',
  '    display_name: "Full-Capacity Hour"\n',
  '    comment: "True when the pool hit all 20 reserved nodes during that hour."\n',
  '  - name: is_congested_hour\n',
  '    expr: is_congested_hour\n',
  '    display_name: "Congested Hour (>=80%)"\n',
  '    comment: "True when pool peak utilization reached at least 80% during that hour."\n',
  '    synonyms: ["peak window", "high load hour"]\n',
  '  - name: workload\n',
  '    expr: workload\n',
  '    display_name: "Workload Type"\n',
  '    comment: "job (batch AIR task) or notebook (interactive AIR session)."\n',
  '    synonyms: ["workload type", "job vs notebook"]\n',
  '  - name: team\n',
  '    expr: team\n',
  '    display_name: "Team"\n',
  '    comment: "Attributed team name, or (no team) if unresolved."\n',
  '    synonyms: ["group", "org", "department"]\n',
  '  - name: team_basis\n',
  '    expr: team_basis\n',
  '    display_name: "Team Attribution Basis"\n',
  '    comment: "How team was resolved for this usage."\n',
  '  - name: use_case\n',
  '    expr: use_case\n',
  '    display_name: "Use Case"\n',
  '    comment: "Attributed use case or project, or (no use case) if unresolved."\n',
  '    synonyms: ["project", "initiative"]\n',
  '  - name: use_case_basis\n',
  '    expr: use_case_basis\n',
  '    display_name: "Use Case Attribution Basis"\n',
  '    comment: "How use_case was resolved for this usage."\n',
  '  - name: policy_id\n',
  '    expr: policy_id\n',
  '    display_name: "Usage Policy ID"\n',
  '    comment: "Databricks usage policy ID, or (none found)."\n',
  '    synonyms: ["usage policy", "chargeback policy"]\n',
  '  - name: identity\n',
  '    expr: identity\n',
  '    display_name: "User Identity"\n',
  '    comment: "Job run-as identity or notebook user (lowercased), or (unknown)."\n',
  '    synonyms: ["user", "owner", "individual"]\n',
  'measures:\n',
  '  - name: gpu_hours\n',
  '    expr: SUM(gpu_hours)\n',
  '    display_name: "GPU-Hours"\n',
  '    comment: "Total active reserved GPU-hours held during the period."\n',
  '    synonyms: ["usage", "consumption", "pool usage"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: node_hours\n',
  '    expr: SUM(node_hours)\n',
  '    display_name: "Node-Hours"\n',
  '    comment: "Total active reserved 8xH100 node-hours (gpu_hours / 8)."\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: dbus\n',
  '    expr: SUM(dbus)\n',
  '    display_name: "DBUs"\n',
  '    comment: "Attributed DBUs (gpu_hours x dbus_per_gpu_hour)."\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: congested_gpu_hours\n',
  '    expr: SUM(congested_gpu_hours)\n',
  '    display_name: "Congested-Hour GPU-Hours"\n',
  '    comment: "GPU-hours consumed during hours when pool peak utilization was 80% or higher."\n',
  '    synonyms: ["peak window gpu hours", "high load consumption", "peak footprint"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: off_peak_gpu_hours\n',
  '    expr: SUM(off_peak_gpu_hours)\n',
  '    display_name: "Off-Peak GPU-Hours"\n',
  '    comment: "GPU-hours consumed during hours when pool peak utilization stayed below 80%."\n',
  '    synonyms: ["non-congested gpu hours", "low load usage"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: full_capacity_gpu_hours\n',
  '    expr: SUM(full_capacity_gpu_hours)\n',
  '    display_name: "Full-Capacity-Hour GPU-Hours"\n',
  '    comment: "GPU-hours consumed during hours that reached 100% pool capacity (20/20 nodes)."\n',
  '    synonyms: ["saturated window usage"]\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: congested_share_pct\n',
  '    expr: MEASURE(congested_gpu_hours) / NULLIF(MEASURE(gpu_hours), 0)\n',
  '    display_name: "Congested-Window Share"\n',
  '    comment: "Share of this entitys GPU-hours occurring during congested hours >=80% peak (0 to 1, formatted as percentage)."\n',
  '    synonyms: ["peak window affinity", "peak hour ratio"]\n',
  '    format:\n',
  '      type: percentage\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: job_gpu_hours\n',
  '    expr: SUM(gpu_hours) FILTER (WHERE workload = ''job'')\n',
  '    display_name: "Job GPU-Hours"\n',
  '    comment: "Active GPU-hours from batch jobs."\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: notebook_gpu_hours\n',
  '    expr: SUM(gpu_hours) FILTER (WHERE workload = ''notebook'')\n',
  '    display_name: "Notebook GPU-Hours"\n',
  '    comment: "Active GPU-hours from interactive notebooks."\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: max, places: 1 }\n',
  '  - name: distinct_users\n',
  '    expr: COUNT(DISTINCT identity)\n',
  '    display_name: "Distinct Users"\n',
  '    comment: "Distinct active users or run-as identities."\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: exact, places: 0 }\n',
  '  - name: distinct_active_hours\n',
  '    expr: COUNT(DISTINCT hour_start_utc)\n',
  '    display_name: "Active Hours"\n',
  '    comment: "Distinct hours with active GPU usage."\n',
  '    format:\n',
  '      type: number\n',
  '      decimal_places: { type: exact, places: 0 }\n',
  '$$');

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## G8 · Sanity check
-- MAGIC Confirms that total GPU-hours and wait GPU-hours match `v_attributed` across the three serving tables and that
-- MAGIC each Unity Catalog Metric View executes cleanly.

-- COMMAND ----------

-- DBTITLE 1,G8 · Sanity check
SELECT 'v_attributed'   AS source, ROUND(SUM(hold_s * gpus) / 3600.0, 2) AS gpu_hours, ROUND(SUM(wait_s * gpus) / 3600.0, 2) AS wait_gpu_hours FROM v_attributed WHERE hold_end IS NOT NULL
UNION ALL
SELECT 'g_workloads',              ROUND(SUM(gpu_hours), 2),              ROUND(SUM(wait_gpu_hours), 2)              FROM g_workloads
UNION ALL
SELECT 'g_pool_hourly',            ROUND(SUM(used_gpu_hours), 2),         ROUND(SUM(wait_gpu_hours), 2)              FROM g_pool_hourly
UNION ALL
SELECT 'g_usage_hourly',           ROUND(SUM(gpu_hours), 2),              CAST(NULL AS DOUBLE)                       FROM g_usage_hourly;

-- COMMAND ----------

-- DBTITLE 1,G8b · Metric View smoke check
SELECT 'mv_gpu_workloads' AS metric_view,
       MEASURE(workload_count) AS rows_or_hours,
       ROUND(MEASURE(gpu_hours), 1) AS gpu_hours
FROM mv_gpu_workloads
UNION ALL
SELECT 'mv_pool_capacity_hourly',
       MEASURE(total_hours),
       ROUND(MEASURE(used_gpu_hours), 1)
FROM mv_pool_capacity_hourly
UNION ALL
SELECT 'mv_gpu_usage_hourly',
       MEASURE(distinct_active_hours),
       ROUND(MEASURE(gpu_hours), 1)
FROM mv_gpu_usage_hourly;
