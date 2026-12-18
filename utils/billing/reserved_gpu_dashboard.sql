-- The datasets of the AIR GPU usage dashboard. Each dataset reads the stage tables that the notebook
-- reserved_gpu_attribution.sql builds in its scratch schema. The dashboard does no attribution of its own, so it
-- shows the same numbers as the notebook. Run the notebook first, and run it again to refresh the dashboard.
--
-- bundles/workspace-notebooks/build_dashboard.py copies each statement into the dashboard JSON (edit here, then
-- rebuild). A line `-- DATASET <name>: <title>` starts a dataset. Each statement also runs as is in the SQL editor,
-- which prompts for the two parameters:
--   catalog  STRING  the catalog of the notebook's scratch schema (`A0 · scratch schema`)
--   schema   STRING  the scratch schema
--
-- The reservation is flat: `reserved_gpus` for every hour between `since` and `until` (v_params). A unit's GPU-hours
-- are spread over the days that it spans, by wall-clock overlap. Days are in the time zone of the SQL warehouse.

-- DATASET reservation: The flat reservation per day, by team and by use case
WITH p AS (
  SELECT * FROM IDENTIFIER(:catalog || '.' || :schema || '.v_params')
),
days AS (
  -- the reservation of each day: reserved_gpus for every hour of the day between since and until
  SELECT d.day,
         p.reserved_gpus * GREATEST(TIMESTAMPDIFF(SECOND,
                             GREATEST(CAST(d.day AS TIMESTAMP), p.since),
                             LEAST(CAST(date_add(d.day, 1) AS TIMESTAMP), p.until)), 0) / 3600.0 AS reservation_gpu_hours
  FROM p
  LATERAL VIEW explode(sequence(to_date(p.since), to_date(p.until))) d AS day
),
parts AS (
  -- each part of a unit's time on its nodes, cut at the days that it spans
  SELECT i.team, i.use_case, i.nodes, d.day,
         GREATEST(TIMESTAMPDIFF(SECOND,
                    GREATEST(i.start_time, CAST(d.day AS TIMESTAMP)),
                    LEAST(i.end_time, CAST(date_add(d.day, 1) AS TIMESTAMP))), 0) AS day_s
  FROM IDENTIFIER(:catalog || '.' || :schema || '.v_unit_intervals') i
  LATERAL VIEW explode(sequence(to_date(i.start_time), to_date(i.end_time))) d AS day
),
used AS (
  SELECT k.split_by, x.day,
         IF(k.split_by = 'team', COALESCE(x.team, '(no team)'), COALESCE(x.use_case, '(no use case)')) AS part,
         SUM(x.nodes * p.nb_gpus * x.day_s) / 3600.0                                                   AS gpu_hours
  FROM parts x
  CROSS JOIN p
  CROSS JOIN (SELECT explode(array('team', 'use case')) AS split_by) k
  WHERE x.day_s > 0
  GROUP BY 1, 2, 3
),
grid AS (
  -- every part on every day, and the part of the reservation that no unit used
  SELECT n.split_by, n.part, d.day, d.reservation_gpu_hours
  FROM (SELECT DISTINCT split_by, part FROM used) n
  CROSS JOIN days d
  UNION ALL
  SELECT k.split_by, '(not used)', d.day, d.reservation_gpu_hours
  FROM days d
  CROSS JOIN (SELECT explode(array('team', 'use case')) AS split_by) k
),
day_used AS (
  SELECT split_by, day, SUM(gpu_hours) AS gpu_hours FROM used GROUP BY 1, 2
),
total AS (
  SELECT SUM(reservation_gpu_hours) AS reservation_gpu_hours FROM days
)
SELECT
  g.split_by                                                                                   AS split_by,
  g.day                                                                                        AS day,
  g.part                                                                                       AS part,
  ROUND(IF(g.part = '(not used)', GREATEST(g.reservation_gpu_hours - COALESCE(t.gpu_hours, 0), 0),
           COALESCE(u.gpu_hours, 0)), 3)                                                       AS gpu_hours,
  ROUND(g.reservation_gpu_hours, 3)                                                            AS reservation_gpu_hours,
  -- this row's part of the whole reservation, in percent: the sum over a part is its share
  100.0 * IF(g.part = '(not used)', GREATEST(g.reservation_gpu_hours - COALESCE(t.gpu_hours, 0), 0),
             COALESCE(u.gpu_hours, 0)) / tt.reservation_gpu_hours                              AS share_pct
FROM grid g
CROSS JOIN total tt
LEFT JOIN used u ON u.split_by = g.split_by AND u.part = g.part AND u.day = g.day
LEFT JOIN day_used t ON t.split_by = g.split_by AND t.day = g.day

-- DATASET usage: Reserved GPU-hours per day
WITH p AS (
  SELECT * FROM IDENTIFIER(:catalog || '.' || :schema || '.v_params')
),
parts AS (
  -- each part of a unit's time on its nodes, cut at the days that it spans
  SELECT i.workload, i.team, i.team_basis, i.use_case, i.use_case_basis, i.policy_id, i.identity, i.nodes, d.day,
         GREATEST(TIMESTAMPDIFF(SECOND,
                    GREATEST(i.start_time, CAST(d.day AS TIMESTAMP)),
                    LEAST(i.end_time, CAST(date_add(d.day, 1) AS TIMESTAMP))), 0) AS day_s
  FROM IDENTIFIER(:catalog || '.' || :schema || '.v_unit_intervals') i
  LATERAL VIEW explode(sequence(to_date(i.start_time), to_date(i.end_time))) d AS day
)
SELECT
  x.day                                                                              AS day,
  x.workload                                                                         AS workload,
  COALESCE(x.team, '(no team)')                                                      AS team,
  x.team_basis                                                                       AS team_basis,
  COALESCE(x.use_case, '(no use case)')                                              AS use_case,
  x.use_case_basis                                                                   AS use_case_basis,
  COALESCE(x.policy_id, '(none found)')                                              AS policy_id,
  COALESCE(lower(trim(x.identity)), '(unknown)')                                     AS identity,
  ROUND(SUM(x.nodes * p.nb_gpus * x.day_s) / 3600.0, 3)                              AS gpu_hours,
  ROUND(SUM(x.nodes * p.nb_gpus * x.day_s) / 3600.0 * MAX(p.dbus_per_gpu_hour), 2)   AS dbus
FROM parts x
CROSS JOIN p
WHERE x.day_s > 0
GROUP BY 1, 2, 3, 4, 5, 6, 7, 8

-- DATASET peaks: Peak nodes held at one moment, per day
SELECT
  k.day                                    AS day,
  k.dim                                    AS dim,
  k.key                                    AS key,
  k.peak_nodes                             AS peak_nodes,
  k.peak_at                                AS peak_at,
  CAST(p.reserved_gpus / p.nb_gpus AS INT) AS reserved_nodes
FROM IDENTIFIER(:catalog || '.' || :schema || '.v_daily_peaks') k
CROSS JOIN IDENTIFIER(:catalog || '.' || :schema || '.v_params') p

-- DATASET job_wait: Wait time taken out of the job runs
SELECT
  CAST(date_trunc('MONTH', a.start_time) AS DATE)     AS month,
  COALESCE(a.team, '(no team)')                       AS team,
  ROUND(SUM(a.counted_hold_s * a.gpus) / 3600.0, 3)   AS counted_gpu_hours,
  ROUND(SUM(a.wait_s * a.gpus) / 3600.0, 3)           AS wait_gpu_hours,
  ROUND(SUM(a.hold_s * a.gpus) / 3600.0, 3)           AS kept_gpu_hours,
  SUM(IF(a.wait_s > 0, 1, 0))                         AS runs_with_wait
FROM IDENTIFIER(:catalog || '.' || :schema || '.v_attributed') a
WHERE a.workload = 'job'
GROUP BY 1, 2
