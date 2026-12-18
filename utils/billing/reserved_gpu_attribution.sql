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
-- MAGIC The cell before a chart says how to read it. The chart cells are Python, so run the notebook on serverless
-- MAGIC compute or on a cluster. A SQL warehouse runs only the SQL cells, and it gives an error at each chart cell.
-- MAGIC `A0b · chart setup` has the code of the charts. A chart cell changes no table.
-- MAGIC
-- MAGIC **Resuming.** To resume, run `A0 · scratch schema` and `A0b · chart setup`, then continue from any cell whose
-- MAGIC input tables exist (`A0a` lists them). Tables don't refresh: after changing `v_params` or any stage, rerun every
-- MAGIC cell below it. Run in a fresh session: a session that ran the old temp-view version still has temp views with the
-- MAGIC same names, and they take precedence over the tables.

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
-- MAGIC ### A0b. Chart setup
-- MAGIC The chart cells are Python. They read the `v_*` tables and draw with matplotlib. This cell has the code of
-- MAGIC all the charts. You do not have to read it. Run it one time in a session, before the first chart cell.
-- MAGIC
-- MAGIC Each chart cell comes after the table that it shows, and it is one line. A chart cell changes no table. If
-- MAGIC a chart has an error, the cell prints the error and the run goes on.
-- MAGIC
-- MAGIC The charts, in the order of the notebook:
-- MAGIC - `A2b chart`: the clocks of a job run, and the three hold measures.
-- MAGIC - `N1 chart`: how N1 makes notebook holds from audit events.
-- MAGIC - `N2a chart`: the notebook GPU-hours on the reservation, and the part that is idle timeout.
-- MAGIC - `N2d chart`: one session under six settings of the longest gap.
-- MAGIC - `N3a chart` and `N4b chart`: where the policy of a notebook hold comes from.
-- MAGIC - `A4 chart` and `A4b chart`: the wait that A4 takes out of the job runs.
-- MAGIC - `A5a chart`, `A6 chart` and `A7f chart`: GPU-hours per month by policy, by team and by use case.
-- MAGIC - `A7 chart`: the units of one day, and the peak of that day.
-- MAGIC - `A7b chart` to `A7e chart`: peak nodes per day for the pool, the use cases, the users and the teams.
-- MAGIC - `B1b chart`: the reserved bill, and the GPU-hours that jobs and notebooks held.
-- MAGIC
-- MAGIC The colors have one meaning in the charts of jobs and notebooks:
-- MAGIC - Blue: a job run on its nodes.
-- MAGIC - Orange: a notebook hold. Light orange is the idle timeout at the end of a hold.
-- MAGIC - Gray: time or hours that do not count. Examples: a run that waits, hours with no policy, capacity that
-- MAGIC   no unit held.
-- MAGIC - A black line: the reservation.
-- MAGIC
-- MAGIC A chart by team, by use case or by policy has its own colors. The legend of the chart names them.

-- COMMAND ----------

-- DBTITLE 1,A0b · chart setup
-- MAGIC %python
-- MAGIC import datetime, decimal, functools, traceback
-- MAGIC import numpy as np
-- MAGIC import pandas as pd
-- MAGIC import matplotlib.pyplot as plt
-- MAGIC import matplotlib.dates as mdates
-- MAGIC from matplotlib.colors import LinearSegmentedColormap
-- MAGIC from matplotlib.lines import Line2D
-- MAGIC from matplotlib.patches import Patch
-- MAGIC from matplotlib.ticker import FuncFormatter, MaxNLocator
-- MAGIC
-- MAGIC SURFACE, INK, INK2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9'
-- MAGIC JOB, NB = '#2a78d6', '#eb6834'          # a job run on its nodes, a notebook hold
-- MAGIC GRAY = '#c3c2b7'                        # does not count: a wait, hours with no policy, capacity that no unit held
-- MAGIC OVER = '#d03b3b'                        # a count above the reservation
-- MAGIC SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']   # teams, use cases, policies: largest first
-- MAGIC OTHER = '#898781'                       # all the smaller teams, use cases or policies together
-- MAGIC BLUES = LinearSegmentedColormap.from_list('blues', ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b'])
-- MAGIC STYLE = {'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE, 'font.size': 9,
-- MAGIC          'text.color': INK, 'axes.edgecolor': GRAY, 'axes.linewidth': 0.8, 'axes.spines.top': False,
-- MAGIC          'axes.spines.right': False, 'axes.grid': True, 'axes.axisbelow': True, 'grid.color': GRID,
-- MAGIC          'grid.linewidth': 0.8, 'axes.labelcolor': INK2, 'axes.labelsize': 9, 'axes.titlesize': 9,
-- MAGIC          'axes.titleweight': 'normal', 'axes.titlecolor': INK2, 'xtick.color': GRAY, 'ytick.color': GRAY,
-- MAGIC          'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
-- MAGIC          'legend.frameon': False, 'legend.fontsize': 8.5, 'figure.dpi': 110}
-- MAGIC
-- MAGIC
-- MAGIC # ---- the parts that all charts share ----------------------------------------------------------------------------
-- MAGIC
-- MAGIC class NoChart(Exception):
-- MAGIC     """The tables have nothing for this chart."""
-- MAGIC
-- MAGIC
-- MAGIC def chart(draw):
-- MAGIC     """Makes a chart safe to run. An error does not stop the notebook: the cell prints it, and the run goes on."""
-- MAGIC     @functools.wraps(draw)
-- MAGIC     def run(*args, **kwargs):
-- MAGIC         try:
-- MAGIC             with plt.rc_context({k: v for k, v in STYLE.items() if k in plt.rcParams}):
-- MAGIC                 draw(*args, **kwargs)
-- MAGIC                 plt.show()
-- MAGIC         except NoChart as e:
-- MAGIC             print(f'No chart: {e}.')
-- MAGIC         except Exception:
-- MAGIC             traceback.print_exc()
-- MAGIC             print('This chart did not draw. The tables are not affected. Go on with the next cell.')
-- MAGIC         finally:
-- MAGIC             plt.close('all')
-- MAGIC     return run
-- MAGIC
-- MAGIC
-- MAGIC def q(sql):
-- MAGIC     """Runs a query. Returns a pandas table with plain numbers and plain timestamps."""
-- MAGIC     df = spark.sql(sql).toPandas()
-- MAGIC     for c in df.columns:
-- MAGIC         s = df[c]
-- MAGIC         if getattr(s.dtype, 'tz', None) is not None:
-- MAGIC             df[c] = s.dt.tz_localize(None)
-- MAGIC         elif s.dtype == object and s.notna().any():
-- MAGIC             v = s.dropna().iloc[0]
-- MAGIC             if isinstance(v, decimal.Decimal):
-- MAGIC                 df[c] = s.astype(float)
-- MAGIC             elif isinstance(v, datetime.date):
-- MAGIC                 df[c] = pd.to_datetime(s)
-- MAGIC     return df
-- MAGIC
-- MAGIC
-- MAGIC def need(df, what):
-- MAGIC     """Stops the chart, with a message, if a table has no rows."""
-- MAGIC     if len(df) == 0:
-- MAGIC         raise NoChart(what)
-- MAGIC     return df
-- MAGIC
-- MAGIC
-- MAGIC def params():
-- MAGIC     """The row of v_params, with the reservation in nodes."""
-- MAGIC     return need(q("SELECT *, CAST(reserved_gpus / nb_gpus AS INT) AS reserved_nodes FROM v_params"), 'v_params is empty').iloc[0]
-- MAGIC
-- MAGIC
-- MAGIC def num(t):
-- MAGIC     """A time, or a column of times, as the number that a plot uses for it."""
-- MAGIC     return mdates.date2num(t.to_numpy() if hasattr(t, 'to_numpy') else t)
-- MAGIC
-- MAGIC
-- MAGIC def hours(td):
-- MAGIC     """A length of time, or a column of them, in hours."""
-- MAGIC     return td / np.timedelta64(1, 'h')
-- MAGIC
-- MAGIC
-- MAGIC def dur(td):
-- MAGIC     """A length of time in words: '2 h 40 min'."""
-- MAGIC     m = int(round(td / np.timedelta64(1, 'm')))
-- MAGIC     return f'{m // 60} h {m % 60:02d} min' if m >= 60 else f'{m} min'
-- MAGIC
-- MAGIC
-- MAGIC def short(v):
-- MAGIC     """A number in a short form: 950, 12.9K, 1.25M."""
-- MAGIC     v = float(v)
-- MAGIC     if abs(v) >= 1e6:
-- MAGIC         return f'{v / 1e6:.3g}M'
-- MAGIC     if abs(v) >= 1e4:
-- MAGIC         return f'{v / 1e3:.3g}K'
-- MAGIC     return f'{v:,.0f}'
-- MAGIC
-- MAGIC
-- MAGIC def panel(title, how, legend=(), rows=1, cols=1, size=(11, 3), heights=None, widths=None, sharex=False):
-- MAGIC     """Makes a figure: the title, a line or two on how to read the chart, the legend, then the plots."""
-- MAGIC     legend = list(legend)
-- MAGIC     longest = max((len(h.get_label()) for h in legend), default=1)
-- MAGIC     legend_cols = max(1, min(len(legend), int(size[0] * 13.5 / (longest + 5))))     # the columns that the labels have room for
-- MAGIC     text = 0.4 + 0.19 * (how.count('\n') + 1)                                        # inches: the title and the lines below it
-- MAGIC     head = text + 0.22 * -(-len(legend) // legend_cols) + 0.08
-- MAGIC     heights = list(heights or [size[1] / rows] * rows)
-- MAGIC     fig = plt.figure(figsize=(size[0], head + sum(heights)), constrained_layout=True)
-- MAGIC     top, body = fig.subfigures(2, 1, height_ratios=[head, sum(heights)])
-- MAGIC     top.text(0.008, 1 - 0.06 / head, title, va='top', fontsize=11.5, fontweight='bold', color=INK)
-- MAGIC     top.text(0.008, 1 - 0.38 / head, how, va='top', fontsize=9, color=INK2, linespacing=1.4)
-- MAGIC     if legend:
-- MAGIC         top.legend(handles=legend, loc='upper left', bbox_to_anchor=(0.008, 1 - text / head), ncol=legend_cols,
-- MAGIC                    borderaxespad=0, handlelength=1.5, handletextpad=0.5, columnspacing=1.8, labelcolor=INK2)
-- MAGIC     gs = body.add_gridspec(rows, cols, height_ratios=heights, width_ratios=widths)
-- MAGIC     axs = np.empty((rows, cols), dtype=object)
-- MAGIC     for r in range(rows):
-- MAGIC         for c in range(cols):
-- MAGIC             axs[r, c] = body.add_subplot(gs[r, c], sharex=axs[0, c] if sharex and r else None)
-- MAGIC     return fig, (axs[0, 0] if rows * cols == 1 else axs.ravel() if 1 in (rows, cols) else axs)
-- MAGIC
-- MAGIC
-- MAGIC def time_axis(ax, t0, t1):
-- MAGIC     """Sets the time range of a plot, and writes the dates in a short form."""
-- MAGIC     ax.set_xlim(num(t0), num(t1))
-- MAGIC     loc = mdates.AutoDateLocator(minticks=4, maxticks=10)
-- MAGIC     ax.xaxis.set_major_locator(loc)
-- MAGIC     ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
-- MAGIC     ax.xaxis.get_offset_text().set_color(INK2)
-- MAGIC
-- MAGIC
-- MAGIC def hbars(ax, y, t0, t1, color, height=0.64, alpha=1.0):
-- MAGIC     """Draws bars from the times t0 to the times t1, on the rows y."""
-- MAGIC     a = num(t0)
-- MAGIC     ax.barh(y, num(t1) - a, left=a, height=height, color=color, alpha=alpha, edgecolor=SURFACE, linewidth=0.6, zorder=2)
-- MAGIC
-- MAGIC
-- MAGIC def cap_line(ax, cap, label=True):
-- MAGIC     """Draws the reservation as a line, with its label at the right of the plot."""
-- MAGIC     ax.axhline(cap, color=INK, linewidth=1, zorder=4)
-- MAGIC     ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
-- MAGIC     if label:
-- MAGIC         ax.annotate(f'reservation:\n{cap} nodes', xy=(1, cap), xycoords=('axes fraction', 'data'), xytext=(5, 0),
-- MAGIC                     textcoords='offset points', va='center', fontsize=8.5, color=INK, annotation_clip=False)
-- MAGIC
-- MAGIC
-- MAGIC def rows_chart(ax, labels, parts, notes=None, unit='GPU-hours'):
-- MAGIC     """Draws one horizontal bar for each label. parts has the segments of the bars: (values, color, alpha)."""
-- MAGIC     y, left = np.arange(len(labels)), np.zeros(len(labels))
-- MAGIC     for v, color, alpha in parts:
-- MAGIC         v = np.asarray(v, dtype=float)
-- MAGIC         ax.barh(y, v, left=left, height=0.5, color=color, alpha=alpha, edgecolor=SURFACE, linewidth=1, zorder=2)
-- MAGIC         left = left + v
-- MAGIC     for i in range(len(labels)):
-- MAGIC         ax.annotate(short(left[i]) if notes is None else notes[i], (left[i], y[i]), xytext=(4, 0),
-- MAGIC                     textcoords='offset points', va='center', fontsize=8.5, color=INK2)
-- MAGIC     ax.set_yticks(y)
-- MAGIC     ax.set_yticklabels(labels)
-- MAGIC     ax.set_ylim(len(labels) - 0.5, -0.5)
-- MAGIC     ax.grid(False, axis='y')
-- MAGIC     ax.set_xlim(0, max(left.max(), 1e-9) * 1.25)
-- MAGIC     ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: short(v)))
-- MAGIC     ax.set_xlabel(unit)
-- MAGIC
-- MAGIC
-- MAGIC def key_colors(total, none):
-- MAGIC     """Gives a color to each key of a table of totals: the six largest keys, then all the rest as one, then `none`.
-- MAGIC
-- MAGIC     Returns the six keys, the order of the colors, the colors, and the name of the group of the rest."""
-- MAGIC     total = total.sort_values(ascending=False)
-- MAGIC     top = [k for k in total.index if k != none][:len(SERIES)]
-- MAGIC     rest = f'{len(total) - len(top) - (none in total.index)} smaller ones'
-- MAGIC     order = top + ([rest] if not rest.startswith('0 ') else []) + ([none] if none in total.index else [])
-- MAGIC     return top, order, {**dict(zip(top, SERIES)), rest: OTHER, none: GRAY}, rest
-- MAGIC
-- MAGIC
-- MAGIC # ---- counts of nodes over time ------------------------------------------------------------------------------------
-- MAGIC
-- MAGIC def node_steps(iv, by='workload', columns=None):
-- MAGIC     """Counts nodes over time. Each row of iv holds `nodes` from start_time to end_time.
-- MAGIC
-- MAGIC     Returns one row for each moment when the count changes, and one column for each value of `by`.
-- MAGIC     A count stays the same until the next row."""
-- MAGIC     ev = pd.concat([pd.DataFrame({'t': iv.start_time.to_numpy(), 'k': iv[by].to_numpy(), 'd': iv.nodes.to_numpy()}),
-- MAGIC                     pd.DataFrame({'t': iv.end_time.to_numpy(), 'k': iv[by].to_numpy(), 'd': -iv.nodes.to_numpy()})])
-- MAGIC     s = ev.groupby(['t', 'k'])['d'].sum().unstack(fill_value=0).sort_index().cumsum()
-- MAGIC     return s if columns is None else s.reindex(columns=columns, fill_value=0)
-- MAGIC
-- MAGIC
-- MAGIC def window(steps, t0, t1):
-- MAGIC     """The part of a count between two times. The first row has the count at t0."""
-- MAGIC     s = steps.reindex(steps.index.union(pd.DatetimeIndex([t0, t1]))).ffill().fillna(0)
-- MAGIC     return s[(s.index >= t0) & (s.index <= t1)]
-- MAGIC
-- MAGIC
-- MAGIC def daily_max(count, days):
-- MAGIC     """The largest value of a count in each day. A day starts with the count that it had at midnight."""
-- MAGIC     count = count.reindex(count.index.union(days)).ffill().fillna(0)
-- MAGIC     return count.groupby(count.index.floor('D')).max().reindex(days, fill_value=0)
-- MAGIC
-- MAGIC
-- MAGIC def stack_steps(ax, s, colors):
-- MAGIC     """Draws a count over time as stacked bands, one band for each column of s. Returns the total."""
-- MAGIC     x, base = num(s.index), np.zeros(len(s))
-- MAGIC     for k in s.columns:
-- MAGIC         top = base + s[k].to_numpy(dtype=float)
-- MAGIC         ax.fill_between(x, base, top, step='post', color=colors[k], alpha=0.45, linewidth=0)
-- MAGIC         ax.step(x, top, where='post', color=colors[k], linewidth=1.3)
-- MAGIC         base = top
-- MAGIC     return base
-- MAGIC
-- MAGIC
-- MAGIC def lanes(iv):
-- MAGIC     """Puts each unit on one lane for each of its nodes. A lane is free again when its unit ends.
-- MAGIC
-- MAGIC     Returns one row for each unit and lane. The number of lanes is the largest count of nodes at one moment."""
-- MAGIC     free, out = [], []
-- MAGIC     for r in iv.sort_values(['start_time', 'end_time']).itertuples(index=False):
-- MAGIC         n = int(r.nodes)
-- MAGIC         for i in range(len(free)):
-- MAGIC             if n and free[i] <= r.start_time:
-- MAGIC                 free[i] = r.end_time
-- MAGIC                 out.append(r._replace(nodes=i))
-- MAGIC                 n -= 1
-- MAGIC         for _ in range(n):
-- MAGIC             free.append(r.end_time)
-- MAGIC             out.append(r._replace(nodes=len(free) - 1))
-- MAGIC     return pd.DataFrame(out).rename(columns={'nodes': 'lane'})
-- MAGIC
-- MAGIC
-- MAGIC def units_before():
-- MAGIC     """The units before the correction of A4, as the first step of v_job_holds reads them.
-- MAGIC
-- MAGIC     One row for each job run or notebook hold: whole nodes, from the start of its counted time to its end."""
-- MAGIC     return q("""
-- MAGIC         SELECT a.workload, a.unit_id, MIN(timestampadd(SECOND, -CAST(a.hold_s AS INT), a.hold_end)) AS start_time,
-- MAGIC                MAX(a.hold_end) AS end_time, CAST(CEIL(ROUND(SUM(a.gpus / p.nb_gpus), 6)) AS INT) AS nodes
-- MAGIC         FROM v_attributed_raw a CROSS JOIN v_params p
-- MAGIC         WHERE a.hold_s > 0 AND a.hold_end IS NOT NULL GROUP BY 1, 2""")
-- MAGIC
-- MAGIC
-- MAGIC def units_after(before):
-- MAGIC     """The units after the correction of A4: the notebook holds, and each part of a job run on its nodes (v_job_holds)."""
-- MAGIC     kept = q("SELECT unit_id, start_time, end_time FROM v_job_holds")
-- MAGIC     notebooks = before[before.workload == 'notebook']
-- MAGIC     if len(kept) == 0:
-- MAGIC         return notebooks
-- MAGIC     kept = kept.merge(before.loc[before.workload == 'job', ['unit_id', 'nodes']], on='unit_id').assign(workload='job')
-- MAGIC     return pd.concat([notebooks, kept], ignore_index=True)
-- MAGIC
-- MAGIC
-- MAGIC # ---- the charts, in the order of the notebook -------------------------------------------------------------------
-- MAGIC
-- MAGIC @chart
-- MAGIC def hold_measures_chart():
-- MAGIC     """A2b. The clocks of the 12 largest runs, and the GPU-hours of all runs under each hold measure."""
-- MAGIC     p = params()
-- MAGIC     r = need(q("""
-- MAGIC         SELECT run_id, gpus, span_s / 3600.0 AS span, COALESCE(setup_s, 0) / 3600.0 AS setup,
-- MAGIC                execution_s / 3600.0 AS execution, COALESCE(cleanup_s, 0) / 3600.0 AS cleanup
-- MAGIC         FROM v_reserved_runs
-- MAGIC         WHERE spec_match = 'reserved accelerator' AND execution_s IS NOT NULL
-- MAGIC         ORDER BY span_s * gpus DESC LIMIT 12"""), 'no reserved run has its durations')
-- MAGIC     t = q("""
-- MAGIC         SELECT COALESCE(result_state, '(no state)') AS state, COUNT(*) AS runs,
-- MAGIC                COALESCE(SUM(execution_s * gpus), 0) / 3600.0 AS execution,
-- MAGIC                SUM((COALESCE(setup_s, 0) + COALESCE(execution_s, 0) + COALESCE(cleanup_s, 0)) * gpus) / 3600.0 AS all_three,
-- MAGIC                SUM(span_s * gpus) / 3600.0 AS span
-- MAGIC         FROM v_reserved_runs WHERE spec_match = 'reserved accelerator' GROUP BY 1 ORDER BY span DESC""")
-- MAGIC     SETUP, CLEANUP, ALL3 = '#1baf7a', '#eda100', '#184f95'
-- MAGIC     fig, (ax, bx) = panel(
-- MAGIC         'A2b. What each hold measure of a job run counts',
-- MAGIC         f"hold_basis = '{p.hold_basis}'. The span goes from the first timeline period of a run to its last period.",
-- MAGIC         [Patch(color=SETUP, label='setup'), Patch(color=JOB, label='execution'), Patch(color=CLEANUP, label='cleanup'),
-- MAGIC          Patch(color=ALL3, label='setup + execution + cleanup'), Patch(color=GRAY, label='span')],
-- MAGIC         cols=2, widths=[3, 2], size=(11, 0.6 + 0.27 * len(r)))
-- MAGIC     y = np.arange(len(r))
-- MAGIC     bar = dict(height=0.5, edgecolor=SURFACE, linewidth=0.6, zorder=2)
-- MAGIC     ax.barh(y, r.span, color=GRAY, **bar)
-- MAGIC     ax.barh(y, r.setup, color=SETUP, **bar)
-- MAGIC     ax.barh(y, r.execution, left=(r.span - r.cleanup - r.execution).clip(lower=0), color=JOB, **bar)
-- MAGIC     ax.barh(y, r.cleanup, left=r.span - r.cleanup, color=CLEANUP, **bar)
-- MAGIC     for i, v in enumerate(r.span):
-- MAGIC         ax.annotate(f'{v:,.1f} h', (v, i), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8, color=INK2)
-- MAGIC     ax.set_title(f'The {len(r)} runs with the most GPU-hours: the clocks of each run', loc='left')
-- MAGIC     ax.set_yticks(y)
-- MAGIC     ax.set_yticklabels([f'run {i} · {g} GPUs' for i, g in zip(r.run_id, r.gpus)], fontsize=8)
-- MAGIC     ax.set_ylim(len(r) - 0.5, -0.5)
-- MAGIC     ax.set_xlim(0, max(r.span.max(), 1e-9) * 1.1)
-- MAGIC     ax.set_xlabel('hours from the first timeline period of the run')
-- MAGIC     ax.grid(False, axis='y')
-- MAGIC     yy = np.arange(len(t))
-- MAGIC     for j, (col, color) in enumerate((('execution', JOB), ('all_three', ALL3), ('span', GRAY))):
-- MAGIC         bx.barh(yy + 0.26 * (j - 1), t[col], height=0.22, color=color, linewidth=0, zorder=2)
-- MAGIC         for i, v in enumerate(t[col]):
-- MAGIC             bx.annotate(short(v), (v, yy[i] + 0.26 * (j - 1)), xytext=(3, 0), textcoords='offset points', va='center',
-- MAGIC                         fontsize=8, color=INK2)
-- MAGIC     bx.set_title('All runs: GPU-hours under each measure', loc='left')
-- MAGIC     bx.set_yticks(yy)
-- MAGIC     bx.set_yticklabels([f'{s}\n{n:,} runs' for s, n in zip(t.state, t.runs)])
-- MAGIC     bx.set_ylim(max(len(t), 5) - 0.5, -0.5)
-- MAGIC     bx.set_xlim(0, max(t.span.max(), 1e-9) * 1.2)
-- MAGIC     bx.xaxis.set_major_formatter(FuncFormatter(lambda v, _: short(v)))
-- MAGIC     bx.set_xlabel('GPU-hours')
-- MAGIC     bx.grid(False, axis='y')
-- MAGIC
-- MAGIC
-- MAGIC @chart
-- MAGIC def holds_chart(sessions=()):
-- MAGIC     """N1. The audit events of up to four sessions, and the holds that N1 makes from them."""
-- MAGIC     p = params()
-- MAGIC     idle = int(p.nb_idle_timeout_min)
-- MAGIC     # one row for each hold: its events, its end, and the shares of the notebooks and users in it
-- MAGIC     h = need(q("""
-- MAGIC         SELECT session_id, island, MIN(hold_start) AS hold_start, MAX(last_activity) AS last_activity,
-- MAGIC                MAX(hold_end) AS hold_end, MAX(ended_by_attach_at) AS moved_at, MAX(contributors) AS contributors,
-- MAGIC                MAX(hold_commands) AS commands,
-- MAGIC                concat_ws(' / ', transform(sort_array(collect_list(share), false),
-- MAGIC                                           x -> concat(CAST(ROUND(100 * x) AS INT), '%'))) AS shares
-- MAGIC         FROM v_nb_sessions GROUP BY 1, 2"""), 'v_nb_sessions has no holds')
-- MAGIC     h['day'] = h.hold_start.dt.floor('D')
-- MAGIC     # cut: the attach to other compute came before the idle timeout
-- MAGIC     h['cut'] = (pd.to_datetime(h.moved_at) < h.last_activity + pd.Timedelta(minutes=idle)).astype(bool)
-- MAGIC     h['length'] = h.hold_end - h.hold_start
-- MAGIC     d = h.groupby(['session_id', 'day'], as_index=False).agg(
-- MAGIC         holds=('island', 'size'), commands=('commands', 'sum'), shared=('contributors', 'max'),
-- MAGIC         cut=('cut', 'max'), length=('length', 'max'))
-- MAGIC
-- MAGIC     picks = []                                             # (session, day, why)
-- MAGIC     def pick(rows, why):
-- MAGIC         rows = rows[~rows.session_id.isin([s for s, _, _ in picks])]
-- MAGIC         if len(rows):
-- MAGIC             picks.append((rows.iloc[0].session_id, rows.iloc[0].day, why))
-- MAGIC     for s in sessions:
-- MAGIC         pick(d[d.session_id == s].sort_values('holds', ascending=False), 'chosen in the cell')
-- MAGIC     if not sessions:
-- MAGIC         pick(d.sort_values(['holds', 'commands'], ascending=False), 'the most holds in one day')
-- MAGIC         pick(d[d.shared > 1].sort_values('commands', ascending=False), 'a hold that several notebooks or users share')
-- MAGIC         pick(d[d.cut.astype(bool)].sort_values('commands', ascending=False), 'an attach to other compute ends the hold')
-- MAGIC         pick(d.sort_values('length', ascending=False), 'the longest hold')
-- MAGIC     if not picks:
-- MAGIC         raise NoChart('v_nb_sessions has none of the sessions that the cell names')
-- MAGIC
-- MAGIC     wins = []                                              # (session, why, its holds of that day, from, to)
-- MAGIC     for s, day, why in picks:
-- MAGIC         g = h[(h.session_id == s) & (h.day == day)].sort_values('hold_start')
-- MAGIC         pad = max((g.hold_end.max() - g.hold_start.min()) * 0.04, pd.Timedelta(minutes=15))
-- MAGIC         wins.append((s, why, g, g.hold_start.min() - pad, g.hold_end.max() + pad))
-- MAGIC     cond = ' OR '.join(f"(compute_id = '{s}' AND event_time >= TIMESTAMP '{a}' AND event_time <= TIMESTAMP '{b}')"
-- MAGIC                        for s, _, _, a, b in wins)
-- MAGIC     ev = q(f"""
-- MAGIC         SELECT compute_id AS session_id, event_time, action_name FROM v_nb_audit
-- MAGIC         WHERE notebook_id IS NOT NULL AND ({cond})
-- MAGIC           AND ((action_name = 'attachNotebook' AND ok) OR action_name IN ('submitCommand', 'runCommand'))""")
-- MAGIC
-- MAGIC     fig, axs = panel(
-- MAGIC         'N1. From audit events to holds',
-- MAGIC         f'A gap of more than {idle} minutes between events ends a hold. '
-- MAGIC         f'A hold counts until {idle} minutes after its last event.',
-- MAGIC         [Line2D([], [], marker='v', color=INK, linestyle='', markersize=7, label='attach'),
-- MAGIC          Line2D([], [], marker='|', color=INK2, linestyle='', markersize=9, label='command'),
-- MAGIC          Patch(color=NB, label='hold: first event to last event'),
-- MAGIC          Patch(color=NB, alpha=0.35, label=f'hold: the {idle} minutes after the last event'),
-- MAGIC          Line2D([], [], marker='X', color=INK, linestyle='', markersize=7, label='attach to other compute')],
-- MAGIC         rows=len(wins), size=(11, 1.3 * len(wins)))
-- MAGIC     for ax, (s, why, g, a, b) in zip(np.atleast_1d(axs), wins):
-- MAGIC         e = ev[ev.session_id == s]
-- MAGIC         att = e[e.action_name == 'attachNotebook'].event_time
-- MAGIC         ax.vlines(num(e[e.action_name != 'attachNotebook'].event_time), 0.8, 1.2, color=INK2, linewidth=0.7)
-- MAGIC         ax.plot(num(att), np.full(len(att), 1.45), 'v', color=INK, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1)
-- MAGIC         hbars(ax, 0, g.hold_start, g.last_activity, NB, height=0.5)
-- MAGIC         hbars(ax, 0, g.last_activity, g.hold_end, NB, height=0.5, alpha=0.35)
-- MAGIC         prev = None
-- MAGIC         for r in g.itertuples():
-- MAGIC             ax.annotate(dur(r.length), (num(r.hold_start), 0.25), xytext=(0, 2), textcoords='offset points',
-- MAGIC                         fontsize=8, color=INK2)
-- MAGIC             if r.cut:
-- MAGIC                 ax.plot(num(r.moved_at), 0, 'X', color=INK, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1, zorder=3)
-- MAGIC             if prev is not None and r.hold_start - prev > 0.12 * (b - a):      # a gap that is wide enough for a label
-- MAGIC                 ax.annotate('', xy=(num(r.hold_start), 1), xytext=(num(prev), 1),
-- MAGIC                             arrowprops=dict(arrowstyle='<->', color=MUTED, linewidth=0.8, shrinkA=3, shrinkB=3))
-- MAGIC                 ax.text((num(prev) + num(r.hold_start)) / 2, 1.12, f'no event for {dur(r.hold_start - prev)}',
-- MAGIC                         ha='center', va='bottom', fontsize=8, color=INK2)
-- MAGIC             prev = r.last_activity
-- MAGIC         shares = g[g.contributors > 1].shares
-- MAGIC         ax.set_title(f'Session {s}: {why}' + (f' (shares by commands: {shares.iloc[0]})' if len(shares) else ''), loc='left')
-- MAGIC         ax.set_yticks([0, 1])
-- MAGIC         ax.set_yticklabels(['holds', 'events'])
-- MAGIC         ax.set_ylim(-0.5, 1.8)
-- MAGIC         ax.grid(False, axis='y')
-- MAGIC         time_axis(ax, a, b)
-- MAGIC
-- MAGIC
-- MAGIC @chart
-- MAGIC def match_chart():
-- MAGIC     """N2a. The notebook GPU-hours of each match: first event to last event, and the idle timeout."""
-- MAGIC     d = need(q("""
-- MAGIC         SELECT nb_match, COUNT(DISTINCT session_id, island) AS holds, SUM(activity_s * gpus) / 3600.0 AS active,
-- MAGIC                SUM((hold_s - activity_s) * gpus) / 3600.0 AS idle
-- MAGIC         FROM v_nb_reserved_sessions GROUP BY 1 ORDER BY 3 DESC"""), 'v_nb_reserved_sessions has no holds')
-- MAGIC     name = {'reserved': 'reserved', 'on-demand GPU': 'on-demand GPU (left out)', 'recent': 'recent (left out)'}
-- MAGIC     fig, ax = panel(
-- MAGIC         'N2a. Notebook GPU-hours by match',
-- MAGIC         "A hold is 'reserved' when its notebook has no on-demand GPU billing in the time of the hold. "
-- MAGIC         'Only these holds go on.',
-- MAGIC         [Patch(color=NB, label='first event to last event'), Patch(color=NB, alpha=0.35, label='idle timeout after the last event')],
-- MAGIC         size=(11, 0.55 + 0.36 * len(d)))
-- MAGIC     rows_chart(ax, [name.get(m, m) for m in d.nb_match], [(d.active, NB, 1), (d.idle, NB, 0.35)],
-- MAGIC                notes=[f'{short(a + i)} GPU-hours in {h:,} holds. {100 * i / max(a + i, 1e-9):.0f}% is idle timeout.'
-- MAGIC                       for a, i, h in zip(d.active, d.idle, d.holds)])
-- MAGIC     ax.set_xlim(0, max((d.active + d.idle).max(), 1e-9) * 1.6)
-- MAGIC
-- MAGIC
-- MAGIC @chart
-- MAGIC def gap_chart(session=None):
-- MAGIC     """N2d. One session: the holds that each setting of the longest gap makes from the same events."""
-- MAGIC     p = params()
-- MAGIC     idle = int(p.nb_idle_timeout_min)
-- MAGIC     first = f"(session_id = '{session}') DESC, " if session else ''
-- MAGIC     ev = need(q(f"""
-- MAGIC         WITH res AS (
-- MAGIC           SELECT workspace_id, session_id FROM v_nb_reserved_sessions GROUP BY 1, 2
-- MAGIC           HAVING MIN(nb_match) = 'reserved' AND MAX(nb_match) = 'reserved'
-- MAGIC         ),
-- MAGIC         ev AS (     -- the events of the reserved sessions, as N2d reads them
-- MAGIC           SELECT e.workspace_id, e.compute_id AS session_id, e.action_name, e.event_time AS end_t,
-- MAGIC                  IF(e.action_name = 'runCommand',
-- MAGIC                     timestamp_millis(unix_millis(e.event_time) - CAST(COALESCE(e.exec_s, 0) * 1000 AS BIGINT)),
-- MAGIC                     e.event_time) AS start_t
-- MAGIC           FROM v_nb_audit e
-- MAGIC           JOIN res r ON r.workspace_id = e.workspace_id AND r.session_id = e.compute_id
-- MAGIC           CROSS JOIN v_params p
-- MAGIC           WHERE e.notebook_id IS NOT NULL AND e.event_time < p.until
-- MAGIC             AND ((e.action_name = 'attachNotebook' AND e.ok) OR e.action_name IN ('submitCommand', 'runCommand'))
-- MAGIC         ),
-- MAGIC         gaps AS (
-- MAGIC           SELECT workspace_id, session_id, start_t, end_t,
-- MAGIC                  LAG(end_t) OVER (PARTITION BY workspace_id, session_id ORDER BY start_t, end_t) AS prev_t
-- MAGIC           FROM ev
-- MAGIC         ),
-- MAGIC         pick AS (   -- one session: 3 days or less if there is one, with the most gaps of 1 to 8 hours
-- MAGIC           SELECT workspace_id, session_id FROM gaps GROUP BY 1, 2
-- MAGIC           ORDER BY {first}(TIMESTAMPDIFF(HOUR, MIN(start_t), MAX(end_t)) <= 72) DESC,
-- MAGIC                    SUM(IF(TIMESTAMPDIFF(MINUTE, prev_t, start_t) BETWEEN 61 AND 480, 1, 0)) DESC, COUNT(*) DESC
-- MAGIC           LIMIT 1
-- MAGIC         )
-- MAGIC         SELECT ev.session_id, ev.action_name, ev.start_t, ev.end_t
-- MAGIC         FROM ev JOIN pick USING (workspace_id, session_id) ORDER BY start_t, end_t"""), 'no reserved notebook session')
-- MAGIC     s0, s1 = ev.start_t.to_numpy(), ev.end_t.to_numpy()
-- MAGIC
-- MAGIC     def holds(gap):
-- MAGIC         """The holds of the session when a gap of up to `gap` minutes does not end a hold. None: no gap ends a hold."""
-- MAGIC         out, a, last = [], s0[0], s1[0]
-- MAGIC         for x, y in zip(s0[1:], s1[1:]):
-- MAGIC             if gap is not None and x > last + np.timedelta64(gap, 'm'):
-- MAGIC                 out.append((a, last))
-- MAGIC                 a, last = x, y
-- MAGIC             else:
-- MAGIC                 last = max(last, y)
-- MAGIC         out.append((a, last))
-- MAGIC         t = pd.DataFrame(out, columns=['start', 'last'])
-- MAGIC         return t.assign(end=(t['last'] + pd.Timedelta(minutes=idle)).clip(upper=p.until))
-- MAGIC
-- MAGIC     settings = [60, 120, 240, 480, 1440, None]              # the settings of N2d
-- MAGIC     tabs = [holds(g) for g in settings]
-- MAGIC     a, b = ev.start_t.min(), max(t.end.max() for t in tabs)
-- MAGIC     pad = max((b - a) * 0.03, pd.Timedelta(minutes=5))
-- MAGIC     fig, ax = panel(
-- MAGIC         f'N2d. Session {ev.session_id.iloc[0]} under six settings of the longest gap',
-- MAGIC         'Each row makes holds from the same events. A longer setting joins holds across the gaps, '
-- MAGIC         'so the session counts more GPU-hours.',
-- MAGIC         [Line2D([], [], marker='v', color=INK, linestyle='', markersize=7, label='attach'),
-- MAGIC          Line2D([], [], marker='|', color=INK2, linestyle='', markersize=9, label='command'),
-- MAGIC          Patch(color=NB, label='holds with the setting of N1'), Patch(color=OTHER, label='holds with a longer setting'),
-- MAGIC          Patch(color=OTHER, alpha=0.35, label='idle timeout after the last event')],
-- MAGIC         size=(11, 2.5))
-- MAGIC     att = ev[ev.action_name == 'attachNotebook'].end_t
-- MAGIC     ax.vlines(num(ev[ev.action_name != 'attachNotebook'].end_t), -0.25, 0.25, color=INK2, linewidth=0.7)
-- MAGIC     ax.plot(num(att), np.full(len(att), -0.42), 'v', color=INK, markersize=6, markeredgecolor=SURFACE, markeredgewidth=1)
-- MAGIC     for i, (g, t) in enumerate(zip(settings, tabs), start=1):
-- MAGIC         color = NB if g == idle else OTHER
-- MAGIC         hbars(ax, i, t.start, t['last'], color, height=0.5)
-- MAGIC         hbars(ax, i, t['last'], t.end, color, height=0.5, alpha=0.35)
-- MAGIC         ax.annotate(f'{len(t)} hold' + ('s' if len(t) > 1 else '') + f', {p.nb_gpus * hours(t.end - t.start).sum():,.0f} GPU-hours',
-- MAGIC                     xy=(1, i), xycoords=('axes fraction', 'data'), xytext=(5, 0), textcoords='offset points', va='center',
-- MAGIC                     fontsize=8.5, color=INK2, annotation_clip=False)
-- MAGIC     ax.set_yticks(range(len(settings) + 1))
-- MAGIC     ax.set_yticklabels(['events'] + ['never split' if g is None else f'{g:,} min' + (' (N1)' if g == idle else '') for g in settings])
-- MAGIC     ax.set_ylim(len(settings) + 0.6, -0.8)
-- MAGIC     ax.grid(False, axis='y')
-- MAGIC     time_axis(ax, a - pad, b + pad)
-- MAGIC
-- MAGIC
-- MAGIC @chart
-- MAGIC def policy_source_chart():
-- MAGIC     """N3a. The reserved notebook GPU-hours by the billing line that gave the policy of the hold."""
-- MAGIC     d = need(q("""
-- MAGIC         SELECT policy_source, COUNT(DISTINCT notebook_id) AS notebooks, SUM(hold_s * gpus) / 3600.0 AS gpu_hours
-- MAGIC         FROM v_nb_session_policy GROUP BY 1 ORDER BY policy_source IS NULL, 3 DESC"""), 'v_nb_session_policy has no holds')
-- MAGIC     name = {'same user, before start': 'a billing line of the same user, before the start of the hold',
-- MAGIC             'same user, after start': 'a billing line of the same user, after the start of the hold',
-- MAGIC             'other user, before start': 'a billing line of a different user, before the start of the hold',
-- MAGIC             'other user, after start': 'a billing line of a different user, after the start of the hold'}
-- MAGIC     found = d.policy_source.notna()
-- MAGIC     total = max(d.gpu_hours.sum(), 1e-9)
-- MAGIC     fig, ax = panel(
-- MAGIC         'N3a. Where the policy of a reserved notebook hold comes from',
-- MAGIC         f'N3 finds a policy for {100 * d[found].gpu_hours.sum() / total:.0f}% of the reserved notebook GPU-hours. '
-- MAGIC         'The policy comes from a billing line of the same notebook.',
-- MAGIC         [Patch(color=NB, label='the hold has a policy'), Patch(color=GRAY, label='the hold has no policy')],
-- MAGIC         size=(11, 0.55 + 0.36 * len(d)))
-- MAGIC     rows_chart(ax, [name.get(s, s) if f else 'the notebook has no billing line with a policy' for s, f in zip(d.policy_source, found)],
-- MAGIC                [(d.gpu_hours.where(found, 0), NB, 1), (d.gpu_hours.where(~found, 0), GRAY, 1)],
-- MAGIC                notes=[f'{short(v)} ({100 * v / total:.0f}%), {n:,} notebooks' for v, n in zip(d.gpu_hours, d.notebooks)])
-- MAGIC
-- MAGIC
-- MAGIC @chart
-- MAGIC def resolution_chart():
-- MAGIC     """N4b. The reserved notebook GPU-hours by the rule of N4 that decided, with and without a policy."""
-- MAGIC     d = need(q("""
-- MAGIC         SELECT resolution, policy_id IS NULL AS n3_null, resolved_policy_id IS NOT NULL AS resolved,
-- MAGIC                SUM(hold_s * gpus) / 3600.0 AS gpu_hours
-- MAGIC         FROM v_nb_session_policy_resolved GROUP BY 1, 2, 3"""), 'v_nb_session_policy_resolved has no holds')
-- MAGIC     d['n3_null'], d['resolved'] = d.n3_null.astype(bool), d.resolved.astype(bool)
-- MAGIC     order = d.groupby('resolution').gpu_hours.sum().sort_values(ascending=False).index
-- MAGIC     part = lambda rows: rows.groupby('resolution').gpu_hours.sum().reindex(order, fill_value=0)
-- MAGIC     total, gap = max(d.gpu_hours.sum(), 1e-9), d[d.n3_null].gpu_hours.sum()
-- MAGIC     fig, (ax, bx) = panel(
-- MAGIC         'N4b. What each rule of N4 decides',
-- MAGIC         f'After N3, {100 * (1 - gap / total):.0f}% of the reserved notebook GPU-hours have a policy. '
-- MAGIC         f'After N4, {100 * d[d.resolved].gpu_hours.sum() / total:.0f}% have a policy.',
-- MAGIC         [Patch(color=NB, label='has a policy after N4'), Patch(color=GRAY, label='has no policy after N4')],
-- MAGIC         cols=2, size=(11, 0.6 + 0.36 * len(order)))
-- MAGIC     rows_chart(ax, list(order), [(part(d[d.resolved]), NB, 1), (part(d[~d.resolved]), GRAY, 1)])
-- MAGIC     rows_chart(bx, list(order), [(part(d[d.n3_null & d.resolved]), NB, 1), (part(d[d.n3_null & ~d.resolved]), GRAY, 1)])
-- MAGIC     ax.set_title('All reserved notebook GPU-hours', loc='left')
-- MAGIC     bx.set_title(f'Only the {short(gap)} GPU-hours that N3 left with no policy', loc='left')
-- MAGIC     bx.set_yticklabels([])
-- MAGIC
-- MAGIC
-- MAGIC @chart
-- MAGIC def wait_chart(day=None):
-- MAGIC     """A4. One time when the count is above the reservation: the count before and after, and each job run."""
-- MAGIC     p = params()
-- MAGIC     cap = int(p.reserved_nodes)
-- MAGIC     raw = need(units_before(), 'v_attributed_raw has no units')
-- MAGIC     fixed = units_after(raw)
-- MAGIC     jobs, kept = raw[raw.workload == 'job'], fixed[fixed.workload == 'job']
-- MAGIC     before = node_steps(raw, columns=['notebook', 'job'])
-- MAGIC     after = node_steps(fixed, columns=['notebook', 'job'])
-- MAGIC
-- MAGIC     # the times when the count before the correction is above the reservation. Times less than 3 hours apart are one.
-- MAGIC     total, t = before.sum(axis=1).to_numpy(), before.index
-- MAGIC     above = (total[:-1] - cap) * hours(t[1:] - t[:-1]).to_numpy()          # node-hours above the reservation, per step
-- MAGIC     spans = []                                                              # [from, to, node-hours above]
-- MAGIC     for i in np.nonzero(above > 0)[0]:
-- MAGIC         if spans and t[i] - spans[-1][1] <= pd.Timedelta(hours=3):
-- MAGIC             spans[-1][1], spans[-1][2] = t[i + 1], spans[-1][2] + above[i]
-- MAGIC         else:
-- MAGIC             spans.append([t[i], t[i + 1], above[i]])
-- MAGIC     if day:
-- MAGIC         spans = [s for s in spans if s[0] < pd.Timestamp(day) + pd.Timedelta(days=1) and s[1] > pd.Timestamp(day)]
-- MAGIC     if not spans:
-- MAGIC         raise NoChart('the count is not above the reservation' + (f' on {day}' if day else '')
-- MAGIC                       + ', so v_job_holds takes no time out')
-- MAGIC     a, b, over = max(spans, key=lambda s: s[2])
-- MAGIC     pad = max((b - a) * 0.15, pd.Timedelta(hours=2))
-- MAGIC     a, b = a - pad, min(b + pad, a + pd.Timedelta(hours=60))
-- MAGIC
-- MAGIC     # the job runs in this time. If there are too many to draw, the runs with the most wait stay.
-- MAGIC     runs = jobs[(jobs.end_time > a) & (jobs.start_time < b)].copy()
-- MAGIC     k = kept[(kept.end_time > a) & (kept.start_time < b)]
-- MAGIC     inside = lambda df: hours(df.end_time.clip(upper=b) - df.start_time.clip(lower=a))
-- MAGIC     runs['wait'] = inside(runs) - runs.unit_id.map(inside(k).groupby(k.unit_id).sum()).fillna(0)
-- MAGIC     more = max(len(runs) - 45, 0)
-- MAGIC     runs = runs.sort_values('wait', ascending=False).head(45).sort_values(['start_time', 'unit_id']).reset_index(drop=True)
-- MAGIC     row = dict(zip(runs.unit_id, runs.index))
-- MAGIC     k = k[k.unit_id.isin(row)]
-- MAGIC
-- MAGIC     fig, (ax, gx) = panel(
-- MAGIC         f'A4. {a:%b %d, %H:%M} to {b:%b %d, %H:%M}: the wait that v_job_holds takes out of the job runs',
-- MAGIC         f'Before the correction, the count is {over * p.nb_gpus:,.0f} GPU-hours above the reservation in this time.\n'
-- MAGIC         'The notebook holds count first. Then the job runs count, the oldest first, while their nodes fit.',
-- MAGIC         [Patch(color=NB, label='notebook holds'), Patch(color=JOB, label='job runs on their nodes'),
-- MAGIC          Patch(color=GRAY, label='job runs that wait (taken out)'),
-- MAGIC          Line2D([], [], color=INK2, linewidth=1.2, label='count before the correction')],
-- MAGIC         rows=2, heights=[2.3, 0.35 + 0.17 * len(runs)], sharex=True)
-- MAGIC     s = pd.concat([window(before, a, b).sum(axis=1).rename('before'), window(after, a, b)], axis=1).sort_index().ffill()
-- MAGIC     top = stack_steps(ax, s[['notebook', 'job']], {'notebook': NB, 'job': JOB})
-- MAGIC     ax.fill_between(num(s.index), top, s.before.to_numpy(dtype=float), step='post', color=GRAY, alpha=0.6, linewidth=0)
-- MAGIC     ax.step(num(s.index), s.before, where='post', color=INK2, linewidth=1.1)
-- MAGIC     cap_line(ax, cap)
-- MAGIC     ax.set_ylabel('nodes')
-- MAGIC     ax.set_ylim(0, max(s.before.max(), cap) * 1.08)
-- MAGIC     ax.tick_params(labelbottom=False)
-- MAGIC     hbars(gx, runs.index, runs.start_time, runs.end_time, GRAY)
-- MAGIC     hbars(gx, k.unit_id.map(row), k.start_time, k.end_time, JOB)
-- MAGIC     gx.set_title('The job runs in this time, the oldest first'
-- MAGIC                  + (f' ({more} more runs with less wait are not in the chart)' if more else ''), loc='left')
-- MAGIC     gx.set_yticks(runs.index)
-- MAGIC     gx.set_yticklabels([f'run {u} · {n} node' + ('s' if n > 1 else '') for u, n in zip(runs.unit_id, runs.nodes)], fontsize=7.5)
-- MAGIC     gx.set_ylim(len(runs) - 0.4, -0.6)
-- MAGIC     gx.grid(False, axis='y')
-- MAGIC     time_axis(gx, a, b)
-- MAGIC
-- MAGIC
-- MAGIC @chart
-- MAGIC def wait_totals_chart():
-- MAGIC     """A4b. The wait per month of the run start, and the largest count of each day before and after the correction."""
-- MAGIC     p = params()
-- MAGIC     cap = int(p.reserved_nodes)
-- MAGIC     m = need(q("""
-- MAGIC         SELECT date_trunc('MONTH', start_time) AS month, SUM(hold_s * gpus) / 3600.0 AS kept, SUM(wait_s * gpus) / 3600.0 AS wait
-- MAGIC         FROM v_attributed WHERE workload = 'job' AND counted_hold_s IS NOT NULL GROUP BY 1 ORDER BY 1"""),
-- MAGIC              'v_attributed has no job run with a hold')
-- MAGIC     # the count of nodes before and after the correction, and its largest value in each day
-- MAGIC     raw = need(units_before(), 'v_attributed_raw has no units')
-- MAGIC     days = pd.date_range(p.since.floor('D'), p.until.floor('D'), freq='D')
-- MAGIC     before = daily_max(node_steps(raw).sum(axis=1), days)
-- MAGIC     after = daily_max(node_steps(units_after(raw)).sum(axis=1), days)
-- MAGIC     wait, counted = m.wait.sum(), max((m.kept + m.wait).sum(), 1e-9)
-- MAGIC     fig, (ax, bx) = panel(
-- MAGIC         'A4b. The wait that A4 takes out of the job runs',
-- MAGIC         f'The correction takes out {short(wait)} GPU-hours. That is {100 * wait / counted:.1f}% of the GPU-hours '
-- MAGIC         'that the timeline counts for the job runs.',
-- MAGIC         [Patch(color=JOB, label='job runs on their nodes'), Patch(color=GRAY, label='wait, or count before the correction'),
-- MAGIC          Line2D([], [], color=INK2, linewidth=1.8, label='count after the correction')],
-- MAGIC         cols=2, widths=[2, 5], size=(11, 2.8))
-- MAGIC     x = np.arange(len(m))
-- MAGIC     ax.bar(x, m.kept, width=0.3, color=JOB, edgecolor=SURFACE, linewidth=1, zorder=2)
-- MAGIC     ax.bar(x, m.wait, bottom=m.kept, width=0.3, color=GRAY, edgecolor=SURFACE, linewidth=1, zorder=2)
-- MAGIC     for i, (k, w) in enumerate(zip(m.kept, m.wait)):
-- MAGIC         ax.annotate(f'{short(w)}\n({100 * w / max(k + w, 1e-9):.0f}%)', (i, k + w), xytext=(0, 3), textcoords='offset points',
-- MAGIC                     ha='center', fontsize=8, color=INK2, linespacing=1.2)
-- MAGIC     ax.set_title('Job GPU-hours per month of the run start', loc='left')
-- MAGIC     ax.set_xticks(x)
-- MAGIC     ax.set_xticklabels([f'{d:%b}' for d in m.month])
-- MAGIC     ax.set_xlim(-0.6, len(m) - 0.4)
-- MAGIC     ax.set_ylim(0, max((m.kept + m.wait).max(), 1e-9) * 1.25)
-- MAGIC     ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: short(v)))
-- MAGIC     ax.grid(False, axis='x')
-- MAGIC     bx.bar(num(days) + 0.5, before, width=0.8, color=GRAY, linewidth=0, zorder=2)
-- MAGIC     bx.step(np.append(num(days), num(days[-1]) + 1), np.append(after, after.iloc[-1]), where='post', color=INK2,
-- MAGIC             linewidth=1.8, zorder=3)
-- MAGIC     cap_line(bx, cap)
-- MAGIC     bx.set_title('Pool: the largest count of nodes at one moment of each day', loc='left')
-- MAGIC     bx.set_ylim(0, max(before.max(), cap) * 1.1)
-- MAGIC     bx.grid(False, axis='x')
-- MAGIC     time_axis(bx, days[0], days[-1] + pd.Timedelta(days=1))
-- MAGIC
-- MAGIC
-- MAGIC @chart
-- MAGIC def months_chart(by):
-- MAGIC     """A5a, A6, A7f. The GPU-hours of each month, stacked by policy, team or use case, on the reservation of the month."""
-- MAGIC     if by == 'policy':
-- MAGIC         name, none, sql = 'A5a. Reserved GPU-hours per usage policy per month', '(no policy found)', """
-- MAGIC             SELECT d.month, d.gpu_hours,
-- MAGIC                    COALESCE(concat(u.use_cases, ' (', left(d.policy_id, 8), ')'), concat('policy ', left(d.policy_id, 8))) AS key
-- MAGIC             FROM v_policy_dbus d
-- MAGIC             LEFT JOIN (SELECT policy_id, concat_ws(' / ', sort_array(collect_set(use_case_name))) AS use_cases
-- MAGIC                        FROM v_policy_use_cases GROUP BY 1) u USING (policy_id)"""
-- MAGIC     elif by == 'team':
-- MAGIC         name, none, sql = 'A6. Reserved GPU-hours per team per month', '(no team)', """
-- MAGIC             SELECT date_trunc('MONTH', start_time) AS month, team AS key, SUM(hold_s * gpus) / 3600.0 AS gpu_hours
-- MAGIC             FROM v_attributed WHERE hold_s IS NOT NULL GROUP BY 1, 2"""
-- MAGIC     elif by == 'use_case':
-- MAGIC         name, none, sql = 'A7f. Reserved GPU-hours per use case per month', '(no use case)', """
-- MAGIC             SELECT date_trunc('MONTH', u.start_time) AS month, u.use_case AS key,
-- MAGIC                    SUM(u.nodes * p.nb_gpus * TIMESTAMPDIFF(SECOND, u.start_time, u.end_time)) / 3600.0 AS gpu_hours
-- MAGIC             FROM v_unit_intervals u CROSS JOIN v_params p GROUP BY 1, 2"""
-- MAGIC     else:
-- MAGIC         raise NoChart("the chart is by 'policy', 'team' or 'use_case'")
-- MAGIC     p = params()
-- MAGIC     d = need(q(sql), 'the table has no GPU-hours')
-- MAGIC     d = d.assign(key=d.key.fillna(none))
-- MAGIC     top, order, colors, rest = key_colors(d.groupby('key').gpu_hours.sum(), none)
-- MAGIC     d = d.assign(key=d.key.where(d.key.isin(top + [none]), rest))
-- MAGIC     t = d.pivot_table(index='month', columns='key', values='gpu_hours', aggfunc='sum', fill_value=0).sort_index()
-- MAGIC     # the reservation of each month: reserved_gpus for every hour of the month between since and until
-- MAGIC     ends = t.index + pd.offsets.MonthBegin(1)
-- MAGIC     res = np.array([p.reserved_gpus * max(hours(min(b, p.until) - max(a, p.since)), 0) for a, b in zip(t.index, ends)])
-- MAGIC     fig, (ax, lx) = panel(
-- MAGIC         name, 'Jobs and notebooks together. The label is the GPU-hours of the month, and their part of the reservation.',
-- MAGIC         cols=2, widths=[2.4, 1], size=(11, 3.1))
-- MAGIC     lx.axis('off')
-- MAGIC     lx.legend(handles=[Patch(color=colors[k], label=k) for k in reversed(order)]
-- MAGIC               + [Patch(color=GRID, label='the reservation of the month')],
-- MAGIC               loc='center left', bbox_to_anchor=(0, 0.5), borderaxespad=0, handlelength=1.5, labelcolor=INK2)
-- MAGIC     x, base = np.arange(len(t)), np.zeros(len(t))
-- MAGIC     ax.bar(x, res, width=0.52, color=GRID, linewidth=0, zorder=1)
-- MAGIC     for k in order:
-- MAGIC         v = t[k].to_numpy(dtype=float)
-- MAGIC         ax.bar(x, v, bottom=base, width=0.3, color=colors[k], edgecolor=SURFACE, linewidth=1, zorder=2)
-- MAGIC         base = base + v
-- MAGIC     for i in range(len(t)):
-- MAGIC         share = f' ({100 * base[i] / res[i]:.0f}%)' if res[i] else ''
-- MAGIC         ax.annotate(short(base[i]) + share, (x[i], max(base[i], res[i])), xytext=(0, 3), textcoords='offset points',
-- MAGIC                     ha='center', fontsize=8.5, color=INK2)
-- MAGIC     ax.set_xticks(x)
-- MAGIC     ax.set_xticklabels([f'{m:%b %Y}' for m in t.index])
-- MAGIC     ax.set_xlim(-0.6, len(t) - 0.4)
-- MAGIC     ax.set_ylim(0, max(res.max(), base.max(), 1e-9) * 1.12)
-- MAGIC     ax.set_ylabel('GPU-hours')
-- MAGIC     ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: short(v)))
-- MAGIC     ax.grid(False, axis='x')
-- MAGIC
-- MAGIC
-- MAGIC @chart
-- MAGIC def day_chart(day=None, color_by='workload'):
-- MAGIC     """A7. One day: the count of nodes at each moment with the peak of the day, and the units on lanes."""
-- MAGIC     p = params()
-- MAGIC     cap = int(p.reserved_nodes)
-- MAGIC     if color_by not in ('workload', 'team', 'use_case'):
-- MAGIC         raise NoChart("color_by is 'workload', 'team' or 'use_case'")
-- MAGIC     pk = need(q("SELECT day, peak_nodes, peak_at FROM v_daily_peaks WHERE dim = 'pool' ORDER BY peak_nodes DESC, day DESC"),
-- MAGIC               'v_daily_peaks has no pool rows')
-- MAGIC     if day:
-- MAGIC         pk = need(pk[pk.day == pd.Timestamp(day)], f'v_daily_peaks has no pool row for {day}')
-- MAGIC     a, peak, at = pk.iloc[0].day, int(pk.iloc[0].peak_nodes), pk.iloc[0].peak_at
-- MAGIC     b = a + pd.Timedelta(days=1)
-- MAGIC     none = {'workload': None, 'team': '(no team)', 'use_case': '(no use case)'}[color_by]
-- MAGIC     key = 'workload' if color_by == 'workload' else f"COALESCE({color_by}, '{none}')"
-- MAGIC     # the units that hold a node on that day, as whole nodes (the same rule as v_daily_peaks)
-- MAGIC     iv = need(q(f"""
-- MAGIC         SELECT unit_id, start_time, end_time, CAST(CEIL(ROUND(SUM(nodes), 6)) AS INT) AS nodes, max_by({key}, nodes) AS key
-- MAGIC         FROM v_unit_intervals WHERE end_time > TIMESTAMP '{a}' AND start_time < TIMESTAMP '{b}'
-- MAGIC         GROUP BY 1, 2, 3"""), f'no unit holds a node on {a:%Y-%m-%d}')
-- MAGIC     if color_by == 'workload':
-- MAGIC         order, colors = ['notebook', 'job'], {'notebook': NB, 'job': JOB}
-- MAGIC         names = {'notebook': 'notebook holds', 'job': 'job runs'}
-- MAGIC     else:
-- MAGIC         # the colors go by the GPU-hours of the whole window, so a team or a use case has the color that it has in A6 or A7f
-- MAGIC         total = q(f"SELECT {key} AS key, SUM(hold_s * gpus) AS total FROM v_attributed GROUP BY 1" if color_by == 'team' else
-- MAGIC                   f"SELECT {key} AS key, SUM(nodes * TIMESTAMPDIFF(SECOND, start_time, end_time)) AS total FROM v_unit_intervals GROUP BY 1")
-- MAGIC         top, order, colors, rest = key_colors(total.set_index('key').total.fillna(0), none)
-- MAGIC         iv['key'] = iv.key.where(iv.key.isin(top + [none]), rest)
-- MAGIC         order = [k for k in order if (iv.key == k).any()]
-- MAGIC         names = {k: k for k in order}
-- MAGIC     L = lanes(iv)
-- MAGIC     n_lanes = int(L.lane.max()) + 1
-- MAGIC
-- MAGIC     fig, (ax, lx) = panel(
-- MAGIC         f'A7. {a:%A, %B %d}: the units of one day, and the peak of the day',
-- MAGIC         f'The pool peak of this day is {peak} of {cap} nodes, at {at:%H:%M}. '
-- MAGIC         'A lane is not a real node: the data does not say which node a unit had.',
-- MAGIC         [Patch(color=colors[k], label=names[k]) for k in order]
-- MAGIC         + [Line2D([], [], marker='o', color=INK, linestyle='', markersize=7, label='the peak of the day')],
-- MAGIC         rows=2, heights=[2.1, 0.35 + 0.16 * max(n_lanes, 6)], sharex=True)
-- MAGIC     stack_steps(ax, window(node_steps(iv, 'key', order), a, b), colors)
-- MAGIC     cap_line(ax, cap)
-- MAGIC     ax.plot(num(at), peak, 'o', color=INK, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, zorder=5)
-- MAGIC     ax.set_ylabel('nodes held')
-- MAGIC     ax.set_ylim(0, max(peak, cap) * 1.12)
-- MAGIC     ax.tick_params(labelbottom=False)
-- MAGIC     hbars(lx, L.lane, L.start_time, L.end_time, L.key.map(colors).tolist(), height=0.74)
-- MAGIC     for x in (ax, lx):
-- MAGIC         x.axvline(num(at), color=INK, linewidth=0.8, zorder=3)
-- MAGIC     lx.set_title('The units of the day, each on one lane for each of its nodes', loc='left')
-- MAGIC     lx.set_ylabel('lanes')
-- MAGIC     ticks = [i for i in range(n_lanes) if (i + 1) % 5 == 0 or i == 0]
-- MAGIC     lx.set_yticks(ticks)
-- MAGIC     lx.set_yticklabels([str(i + 1) for i in ticks])
-- MAGIC     lx.set_ylim(-0.6, max(n_lanes, 6) - 0.4)
-- MAGIC     lx.grid(False, axis='y')
-- MAGIC     time_axis(lx, a, b)
-- MAGIC
-- MAGIC
-- MAGIC @chart
-- MAGIC def pool_peaks_chart():
-- MAGIC     """A7b. The peak nodes of each day: jobs and notebooks together, and each workload alone."""
-- MAGIC     p = params()
-- MAGIC     cap = int(p.reserved_nodes)
-- MAGIC     d = need(q("SELECT day, key, peak_nodes FROM v_daily_peaks WHERE dim IN ('pool', 'workload')"), 'v_daily_peaks has no rows')
-- MAGIC     t = d.pivot_table(index='day', columns='key', values='peak_nodes', aggfunc='max', fill_value=0).sort_index()
-- MAGIC     t = t.reindex(columns=['all', 'job', 'notebook'], fill_value=0)
-- MAGIC     at_cap, over = int((t['all'] >= cap).sum()), int((t['all'] > cap).sum())
-- MAGIC     fig, axs = panel(
-- MAGIC         'A7b. Pool: the most nodes held at one moment of each day',
-- MAGIC         f'The pool held all {cap} nodes of the reservation on {at_cap} of {len(t)} days. '
-- MAGIC         + (f'{over} days go above the reservation (red): see A7g.' if over else 'No day goes above the reservation.'),
-- MAGIC         rows=3, size=(11, 3.9), sharex=True)
-- MAGIC     for ax, (k, color, name) in zip(axs, (('all', INK2, 'Jobs and notebooks together (peak_nodes)'),
-- MAGIC                                            ('job', JOB, 'Job runs alone (peak_job_nodes)'),
-- MAGIC                                            ('notebook', NB, 'Notebook holds alone (peak_nb_nodes)'))):
-- MAGIC         ax.bar(num(t.index) + 0.5, t[k], width=0.8, color=np.where(t[k] > cap, OVER, color), linewidth=0, zorder=2)
-- MAGIC         cap_line(ax, cap, label=k == 'all')
-- MAGIC         ax.set_title(name, loc='left')
-- MAGIC         ax.set_ylim(0, max(t['all'].max(), cap) * 1.12)
-- MAGIC         ax.grid(False, axis='x')
-- MAGIC         ax.tick_params(labelbottom=k == 'notebook')
-- MAGIC     time_axis(axs[-1], t.index[0], t.index[-1] + pd.Timedelta(days=1))
-- MAGIC
-- MAGIC
-- MAGIC @chart
-- MAGIC def peaks_chart(dim, rows=20):
-- MAGIC     """A7c, A7d, A7e. The peak nodes of each use case, user or team on each day (v_daily_peaks), as a grid."""
-- MAGIC     if dim not in ('use_case', 'identity', 'team'):
-- MAGIC         raise NoChart("the chart is by 'use_case', 'identity' or 'team'")
-- MAGIC     title, how = {
-- MAGIC         'use_case': ('A7c. Peak nodes per day, by use case',
-- MAGIC                      "A darker square is a higher peak. '(unknown)' has the units with no use case."),
-- MAGIC         'identity': ('A7d. Peak nodes per day, by user',
-- MAGIC                      'A darker square is a higher peak. A user is the run-as identity of a job or the user of a notebook.'),
-- MAGIC         'team': ('A7e. Peak nodes per day, by team',
-- MAGIC                  "A darker square is a higher peak. '(unknown)' has the units with no team.")}[dim]
-- MAGIC     d = need(q(f"SELECT day, key, peak_nodes FROM v_daily_peaks WHERE dim = '{dim}' AND peak_nodes > 0"),
-- MAGIC              f"v_daily_peaks has no peak for '{dim}'")
-- MAGIC     t = d.pivot_table(index='key', columns='day', values='peak_nodes', aggfunc='max', fill_value=0)
-- MAGIC     t = t.loc[t.sum(axis=1).sort_values(ascending=False).index]
-- MAGIC     more, t = max(len(t) - rows, 0), t.iloc[:rows]
-- MAGIC     days = pd.date_range(d.day.min(), d.day.max(), freq='D')
-- MAGIC     t = t.reindex(columns=days, fill_value=0)
-- MAGIC     if more:
-- MAGIC         how += f'\nThe chart has the {rows} rows with the most node-days. {more} more are in the table only.'
-- MAGIC     fig, (ax, cx) = panel(title, how, cols=2, widths=[70, 1], size=(11, max(1.1, 0.45 + 0.22 * len(t))))
-- MAGIC     edges = np.append(num(days), num(days[-1]) + 1)
-- MAGIC     mesh = ax.pcolormesh(edges, np.arange(len(t) + 1), np.ma.masked_equal(t.to_numpy(dtype=float), 0), cmap=BLUES,
-- MAGIC                          vmin=1, vmax=max(float(t.to_numpy().max()), 2), edgecolors=SURFACE, linewidth=0.3)
-- MAGIC     ax.set_ylim(len(t), 0)
-- MAGIC     ax.set_yticks(np.arange(len(t)) + 0.5)
-- MAGIC     ax.set_yticklabels([f'{k if len(str(k)) <= 34 else str(k)[:33] + "…"}   max {int(v)}' for k, v in zip(t.index, t.max(axis=1))])
-- MAGIC     ax.grid(False)
-- MAGIC     time_axis(ax, days[0], days[-1] + pd.Timedelta(days=1))
-- MAGIC     bar = fig.colorbar(mesh, cax=cx)
-- MAGIC     bar.set_label('peak nodes')
-- MAGIC     cx.yaxis.set_major_locator(MaxNLocator(nbins=max(2, min(6, len(t))), integer=True))
-- MAGIC     bar.outline.set_visible(False)
-- MAGIC
-- MAGIC
-- MAGIC @chart
-- MAGIC def bill_chart():
-- MAGIC     """B1b. The reserved bill and the GPU-hours that jobs and notebooks held: the whole window, and each week."""
-- MAGIC     w = need(q("""
-- MAGIC         SELECT date_trunc('WEEK', d.usage_date) AS week, COUNT(*) AS days, SUM(d.implied_gpu_hours) AS billed,
-- MAGIC                SUM(COALESCE(j.job_gpu_hours, 0)) AS jobs, SUM(COALESCE(j.nb_gpu_hours, 0)) AS notebooks
-- MAGIC         FROM v_reserved_daily d
-- MAGIC         LEFT JOIN (SELECT to_date(start_time) AS usage_date,
-- MAGIC                           SUM(IF(workload = 'job', hold_s * gpus, 0)) / 3600.0 AS job_gpu_hours,
-- MAGIC                           SUM(IF(workload = 'notebook', hold_s * gpus, 0)) / 3600.0 AS nb_gpu_hours
-- MAGIC                    FROM v_attributed GROUP BY 1) j USING (usage_date)
-- MAGIC         GROUP BY 1 HAVING SUM(d.implied_gpu_hours) > 0 ORDER BY 1"""), 'v_reserved_daily has no billed day')
-- MAGIC     billed, jobs, notebooks = w.billed.sum(), w.jobs.sum(), w.notebooks.sum()
-- MAGIC     parts = [('job runs', jobs, JOB, 'white'), ('notebook holds', notebooks, NB, 'white'),
-- MAGIC              ('held by no unit', max(billed - jobs - notebooks, 0), GRAY, INK)]
-- MAGIC     whole = sum(v for _, v, _, _ in parts)
-- MAGIC     fig, (sx, ax) = panel(
-- MAGIC         'B1b. The reserved bill, and the GPU-hours that jobs and notebooks held',
-- MAGIC         f'The bill pays for {short(billed)} GPU-hours. The job runs and the notebook holds held '
-- MAGIC         f'{100 * (jobs + notebooks) / billed:.0f}% of them.',
-- MAGIC         [Patch(color=c, label=f'{name}: {short(v)} GPU-hours') for name, v, c, _ in parts]
-- MAGIC         + [Patch(color=GRID, label='the bill of the week')],
-- MAGIC         rows=2, heights=[0.36, 2.7])
-- MAGIC     left = 0
-- MAGIC     for name, v, c, ink in parts:
-- MAGIC         sx.barh(0, v, left=left, height=0.75, color=c, edgecolor=SURFACE, linewidth=2)
-- MAGIC         if v / whole > 0.05:
-- MAGIC             sx.text(left + v / 2, 0, f'{100 * v / whole:.0f}%', ha='center', va='center', color=ink, fontsize=9, fontweight='bold')
-- MAGIC         left += v
-- MAGIC     sx.set_xlim(0, whole)
-- MAGIC     sx.axis('off')
-- MAGIC     x = num(w.week) + 3.5
-- MAGIC     ax.bar(x, w.billed, width=5.6, color=GRID, linewidth=0, zorder=1)
-- MAGIC     ax.bar(x, w.jobs, width=3.2, color=JOB, edgecolor=SURFACE, linewidth=1, zorder=2)
-- MAGIC     ax.bar(x, w.notebooks, bottom=w.jobs, width=3.2, color=NB, edgecolor=SURFACE, linewidth=1, zorder=2)
-- MAGIC     share = ((w.jobs + w.notebooks) / w.billed)[w.days == 7]
-- MAGIC     for i in ({share.idxmax(), share.idxmin()} if len(share) else ()):
-- MAGIC         ax.annotate(f'{100 * share[i]:.0f}%', (x[i], max(w.billed[i], w.jobs[i] + w.notebooks[i])), xytext=(0, 3),
-- MAGIC                     textcoords='offset points', ha='center', fontsize=8.5, color=INK2)
-- MAGIC     ax.set_title('Per week. The labels are the full weeks with the highest and the lowest part of the bill.', loc='left')
-- MAGIC     ax.set_ylabel('GPU-hours per week')
-- MAGIC     ax.set_ylim(0, max(w.billed.max(), (w.jobs + w.notebooks).max()) * 1.1)
-- MAGIC     ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: short(v)))
-- MAGIC     ax.grid(False, axis='x')
-- MAGIC     time_axis(ax, w.week.min(), w.week.max() + pd.Timedelta(days=7))
-- MAGIC
-- MAGIC
-- MAGIC print('The chart code is ready.')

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
-- MAGIC The left plot shows the clocks of the 12 runs with the most GPU-hours. A bar starts at the first timeline
-- MAGIC period of the run and ends at the last period. That length is the span. The colors show the parts of the
-- MAGIC span that the clocks of the Jobs timeline count. The chart puts the setup at the start and the cleanup at
-- MAGIC the end, as A4 does.
-- MAGIC
-- MAGIC The right plot has the totals of the table: the GPU-hours of all runs under each hold measure. `hold_basis`
-- MAGIC names the measure that the notebook uses.
-- MAGIC
-- MAGIC For an AIR task, the execution clock starts at the submission of the run. So the execution time has the
-- MAGIC wait for a node in it. A4 · v_job_holds takes that wait out.

-- COMMAND ----------

-- DBTITLE 1,A2b chart. What each hold measure counts
-- MAGIC %python
-- MAGIC hold_measures_chart()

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
-- MAGIC The chart shows how N1 makes holds from the audit events of one session. It draws up to four sessions, one
-- MAGIC day each. To see other sessions, put their IDs in `sessions`.
-- MAGIC
-- MAGIC How to read a plot:
-- MAGIC - The upper row has the events. A triangle is an attach. A short line is a command.
-- MAGIC - The lower row has the holds. The dark part goes from the first event of the hold to its last event. The
-- MAGIC   light part is the idle timeout: the session keeps its node for `nb_idle_timeout_min` after the last event.
-- MAGIC - An arrow marks a gap with no event that is longer than the idle timeout. The hold ends before the gap, and
-- MAGIC   the next event starts a new hold.
-- MAGIC - A cross marks an attach of the notebook to other compute. That attach ends the hold before the timeout.
-- MAGIC
-- MAGIC The audit has no end time for a command. So a cell that runs for longer than the timeout looks like a gap.

-- COMMAND ----------

-- DBTITLE 1,N1 chart. From audit events to holds
-- MAGIC %python
-- MAGIC # sessions: AIR session IDs to draw, such as ['0915-101500-ab12cd34-cnx']. Empty: the chart picks four examples.
-- MAGIC holds_chart(sessions=[])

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
-- MAGIC One bar for each match. The dark part is the time from the first event of a hold to its last event. The
-- MAGIC light part is the idle timeout after the last event. Only the 'reserved' holds go on to N3.

-- COMMAND ----------

-- DBTITLE 1,N2a chart. Notebook GPU-hours by match
-- MAGIC %python
-- MAGIC match_chart()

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
-- MAGIC The chart shows what the rows of N2d mean, on one session. To see a different session, set `session`.
-- MAGIC
-- MAGIC The top row has the events of the session. Each row below it makes holds from the same events, with a
-- MAGIC different setting for the longest gap that does not end a hold. The orange row is the setting of N1. A
-- MAGIC longer setting joins holds across the gaps, so the session counts more GPU-hours. The label at the right
-- MAGIC gives the holds and the GPU-hours of this session under each setting.
-- MAGIC
-- MAGIC The table above has the totals for all sessions. This chart does not cut a hold at an attach to other
-- MAGIC compute, the same as N2d.

-- COMMAND ----------

-- DBTITLE 1,N2d chart. One session under six gap settings
-- MAGIC %python
-- MAGIC # session: an AIR session ID. None: the chart picks a session of 3 days or less with the most gaps of 1 to 8 hours.
-- MAGIC gap_chart(session=None)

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
-- MAGIC One bar for each source of the policy, in reserved notebook GPU-hours. The gray bar has the holds with no
-- MAGIC policy after N3. N4 works on those holds.

-- COMMAND ----------

-- DBTITLE 1,N3a chart. Where the policy of a hold comes from
-- MAGIC %python
-- MAGIC policy_source_chart()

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
-- MAGIC One row for each resolution. Orange hours have a policy after N4. Gray hours have no policy.
-- MAGIC
-- MAGIC The left plot has all the reserved notebook GPU-hours. The right plot has only the hours that N3 left with
-- MAGIC no policy, so it shows where that gap went.

-- COMMAND ----------

-- DBTITLE 1,N4b chart. What each rule of N4 decides
-- MAGIC %python
-- MAGIC resolution_chart()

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
-- MAGIC ### A4 chart. The wait that v_job_holds takes out
-- MAGIC The chart shows the correction of `v_job_holds` at one time when the count goes above the reservation. It
-- MAGIC picks the time with the largest count above the reservation. To see a time on a different day, set `day`.
-- MAGIC
-- MAGIC The upper plot counts nodes:
-- MAGIC - Orange: the nodes of the notebook holds. They count first.
-- MAGIC - Blue: the nodes of the job runs that have their nodes.
-- MAGIC - Gray: the nodes of the job runs that wait. The correction takes this part out.
-- MAGIC - The dark line is the count before the correction. It goes above the reservation.
-- MAGIC
-- MAGIC The lower plot has one row for each job run, the oldest first. Blue is the time when the run is on its
-- MAGIC nodes. Gray is the time when the run waits, because the notebook holds and the runs above it have the nodes.
-- MAGIC A run with many nodes can wait while a run with fewer nodes below it has its nodes.
-- MAGIC
-- MAGIC A run can change between blue and gray more than one time. The query decides at each moment, from the
-- MAGIC start order only. No record has the real start of a run, so the query can give a wait to the wrong run. The
-- MAGIC count in the upper plot is correct at each moment.

-- COMMAND ----------

-- DBTITLE 1,A4 chart. The wait that v_job_holds takes out
-- MAGIC %python
-- MAGIC # day: 'YYYY-MM-DD'. None: the chart picks the time with the largest count above the reservation.
-- MAGIC wait_chart(day=None)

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
-- MAGIC ### A4b chart. The wait per month, and the pool before and after
-- MAGIC The left plot has one bar for each month of the run start. Blue is the GPU-hours that the job runs keep. Gray
-- MAGIC is the wait that `v_job_holds` takes out. The label gives the wait and its part of the counted GPU-hours.
-- MAGIC
-- MAGIC The right plot has one value for each day: the largest count of nodes at one moment, for jobs and notebooks
-- MAGIC together. The gray bars are the count before the correction. The dark line is the count after it. A7b
-- MAGIC gives the same value as `peak_nodes`. The dark line stays at or below the reservation.

-- COMMAND ----------

-- DBTITLE 1,A4b chart. The wait per month, and the pool before and after
-- MAGIC %python
-- MAGIC wait_totals_chart()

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
-- MAGIC One bar for each month, by the start of the run or the hold. The colors are the six policies with the most
-- MAGIC GPU-hours. A policy has the name of its use case when N4 found one. The DBUs are these GPU-hours multiplied
-- MAGIC by `dbus_per_gpu_hour`, so the shape is the same.
-- MAGIC
-- MAGIC The light bar behind each month is the reservation of that month. The label gives the attributed GPU-hours
-- MAGIC and their part of the reservation.

-- COMMAND ----------

-- DBTITLE 1,A5a chart. GPU-hours per policy per month
-- MAGIC %python
-- MAGIC months_chart('policy')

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
-- MAGIC %python
-- MAGIC months_chart('team')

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
-- MAGIC ### A7 chart. The units of one day, and its peak
-- MAGIC The chart shows one day of `v_unit_intervals`, and the peak that `v_daily_peaks` has for it. It picks the
-- MAGIC day with the highest pool peak. To see a different day, set `day`. To color the units by team or by use
-- MAGIC case, set `color_by`.
-- MAGIC
-- MAGIC The upper plot is the count of nodes that the units hold at each moment. The dot is the peak of the day.
-- MAGIC
-- MAGIC The lower plot has the units of the day. A unit is on one lane for each of its nodes, from its start to its
-- MAGIC end. The count at a moment is the number of lanes that have a bar at that moment. The line at the peak goes
-- MAGIC through as many bars as the peak has nodes.
-- MAGIC
-- MAGIC A lane is not a real node. The data does not say which node a unit had. The chart puts each unit on the
-- MAGIC lowest lanes that are free.

-- COMMAND ----------

-- DBTITLE 1,A7 chart. The units of one day, and its peak
-- MAGIC %python
-- MAGIC # day: 'YYYY-MM-DD'. None: the chart picks the day with the highest pool peak.
-- MAGIC # color_by: 'workload', 'team' or 'use_case'.
-- MAGIC day_chart(day=None, color_by='workload')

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
-- MAGIC One bar for each day, in three plots. The upper plot is `peak_nodes`: the most nodes that jobs and notebooks
-- MAGIC held together at one moment of the day. The two lower plots are the peak of each workload alone. Those two
-- MAGIC peaks can be at different moments of the day, so they do not add up to the upper plot.

-- COMMAND ----------

-- DBTITLE 1,A7b chart. Pool: peak nodes per day
-- MAGIC %python
-- MAGIC pool_peaks_chart()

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
-- MAGIC One row for each use case and one column for each day. A darker square is a higher peak. A day with no
-- MAGIC square has no node. The label of a row gives the highest peak of the use case.

-- COMMAND ----------

-- DBTITLE 1,A7c chart. Use case: peak nodes per day
-- MAGIC %python
-- MAGIC peaks_chart('use_case')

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
-- MAGIC %python
-- MAGIC peaks_chart('identity')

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
-- MAGIC %python
-- MAGIC peaks_chart('team')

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
-- MAGIC The same chart as A5a, by use case. '(no use case)' has the units whose policy and user do not give one
-- MAGIC use case.

-- COMMAND ----------

-- DBTITLE 1,A7f chart. GPU-hours per use case per month
-- MAGIC %python
-- MAGIC months_chart('use_case')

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
-- MAGIC The bar at the top is the whole window. Its full length is the GPU-hours that the reserved bill pays for.
-- MAGIC Blue is the part that the job runs held. Orange is the part that the notebook holds held. Gray is capacity
-- MAGIC that no unit held.
-- MAGIC
-- MAGIC The lower plot has one bar for each week. The light bar is the bill of the week. If the blue and orange bar
-- MAGIC goes above the light bar, the notebook counts more than the bill paid for.

-- COMMAND ----------

-- DBTITLE 1,B1b chart. The bill and the attributed GPU-hours
-- MAGIC %python
-- MAGIC bill_chart()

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
