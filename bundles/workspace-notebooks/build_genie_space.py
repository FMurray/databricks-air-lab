#!/usr/bin/env python3
"""Build src/air_gpu_capacity.geniespace.json for the AIR GPU capacity Genie Agent.

    python3 bundles/workspace-notebooks/build_genie_space.py           # rewrite the Genie space JSON
    python3 bundles/workspace-notebooks/build_genie_space.py --check   # exit 1 if it's out of date

Generates a schema-validated serialized_space v2 template with __CATALOG__.__SCHEMA__ placeholders.
deploy.py substitutes --var catalog=<catalog> and --var schema=<schema> at deploy time.
The 4 attached sources are built by utils/billing/reserved_gpu_genie_layer.sql:
  - mv_gpu_workloads        (Metric View on g_workloads)
  - mv_pool_capacity_hourly (Metric View on g_pool_hourly)
  - mv_gpu_usage_hourly     (Metric View on g_usage_hourly)
  - g_daily_peaks           (View on v_daily_peaks)

Stdlib only.
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "src" / "air_gpu_capacity.geniespace.json"

CATALOG_TOKEN = "__CATALOG__"
SCHEMA_TOKEN = "__SCHEMA__"
PREFIX = f"{CATALOG_TOKEN}.{SCHEMA_TOKEN}"

NS = uuid.UUID("a4b81f32-7c9e-4e11-9a8d-55c6e0a2f109")


def stable_id(kind: str, key: str) -> str:
    """Deterministic 32-char lowercase hex ID, unique across all sections."""
    return uuid.uuid5(NS, f"{kind}:{key}").hex


def tbl(name: str) -> str:
    return f"{PREFIX}.{name}"


def col_cfg(
    column_name: str,
    *,
    description: str | None = None,
    synonyms: list[str] | None = None,
    format_assistance: bool = False,
    entity_matching: bool = False,
    exclude: bool = False,
) -> dict:
    entry: dict = {"column_name": column_name}
    if description:
        entry["description"] = [description]
    if synonyms:
        entry["synonyms"] = synonyms
    if format_assistance:
        entry["enable_format_assistance"] = True
    if entity_matching:
        entry["enable_entity_matching"] = True
    if exclude:
        entry["exclude"] = True
    return entry


def data_sources() -> dict:
    # Metric View semantic metadata (descriptions, display_name, synonyms, formats) lives in UC DDL.
    # column_configs here adds space-only prompt matching (format_assistance + entity_matching) on
    # categorical dimensions, plus full column metadata for the plain view g_daily_peaks.
    mv_workloads_cols = [
        col_cfg("duration_bucket", format_assistance=True, entity_matching=True),
        col_cfg("policy_id", format_assistance=True),
        col_cfg("size_bucket", format_assistance=True, entity_matching=True),
        col_cfg("start_day_of_week_et", format_assistance=True, entity_matching=True),
        col_cfg("start_time_band_et", format_assistance=True, entity_matching=True),
        col_cfg("start_time_band_ist", format_assistance=True, entity_matching=True),
        col_cfg("team", format_assistance=True, entity_matching=True),
        col_cfg("team_basis", format_assistance=True, entity_matching=True),
        col_cfg("use_case", format_assistance=True, entity_matching=True),
        col_cfg("use_case_basis", format_assistance=True, entity_matching=True),
        col_cfg("workload", format_assistance=True, entity_matching=True),
    ]

    mv_pool_cols = [
        col_cfg("congestion_tier", format_assistance=True, entity_matching=True),
        col_cfg("day_of_week_et", format_assistance=True, entity_matching=True),
        col_cfg("time_band_et", format_assistance=True, entity_matching=True),
        col_cfg("time_band_ist", format_assistance=True, entity_matching=True),
    ]

    mv_usage_cols = [
        col_cfg("congestion_tier", format_assistance=True, entity_matching=True),
        col_cfg("day_of_week_et", format_assistance=True, entity_matching=True),
        col_cfg("policy_id", format_assistance=True),
        col_cfg("team", format_assistance=True, entity_matching=True),
        col_cfg("team_basis", format_assistance=True, entity_matching=True),
        col_cfg("time_band_et", format_assistance=True, entity_matching=True),
        col_cfg("time_band_ist", format_assistance=True, entity_matching=True),
        col_cfg("use_case", format_assistance=True, entity_matching=True),
        col_cfg("use_case_basis", format_assistance=True, entity_matching=True),
        col_cfg("workload", format_assistance=True, entity_matching=True),
    ]

    daily_peaks_cols = [
        col_cfg(
            "day",
            description="Calendar day of the daily peak concurrency measurement.",
            synonyms=["date"],
        ),
        col_cfg(
            "dim",
            description="Entity level: pool (whole pool, key='all'), workload ('job' or 'notebook'), team, use_case, or identity.",
            synonyms=["dimension", "granularity", "entity type"],
            format_assistance=True,
            entity_matching=True,
        ),
        col_cfg(
            "key",
            description="Entity name within dim ('all' for pool, 'job'/'notebook' for workload, or team/use case/user).",
            synonyms=["entity", "name", "team", "use case", "user"],
            format_assistance=True,
            entity_matching=True,
        ),
        col_cfg(
            "peak_at_et",
            description="US Eastern timestamp when peak_nodes was reached on that day.",
            synonyms=["peak time"],
        ),
        col_cfg("peak_at_utc", exclude=True),
        col_cfg(
            "peak_nodes",
            description="Maximum concurrent whole nodes held at a single instant that day. Always aggregate with MAX, never SUM.",
            synonyms=["peak concurrent nodes", "max nodes", "concurrency peak"],
        ),
        col_cfg(
            "peak_share_of_pool_pct",
            description="Peak concurrent nodes as a percentage of reserved_nodes (0 to 100).",
            synonyms=["peak pool share", "peak utilization pct"],
        ),
        col_cfg(
            "reserved_nodes",
            description="Total flat reserved nodes in the pool (20 nodes of 8 H100 GPUs).",
            synonyms=["pool size", "capacity nodes"],
        ),
    ]

    tables = [
        {
            "identifier": tbl("g_daily_peaks"),
            "column_configs": sorted(daily_peaks_cols, key=lambda c: c["column_name"]),
        },
        {
            "identifier": tbl("mv_gpu_usage_hourly"),
            "column_configs": sorted(mv_usage_cols, key=lambda c: c["column_name"]),
        },
        {
            "identifier": tbl("mv_gpu_workloads"),
            "column_configs": sorted(mv_workloads_cols, key=lambda c: c["column_name"]),
        },
        {
            "identifier": tbl("mv_pool_capacity_hourly"),
            "column_configs": sorted(mv_pool_cols, key=lambda c: c["column_name"]),
        },
    ]
    return {"tables": sorted(tables, key=lambda t: t["identifier"])}


def sample_questions() -> list[dict]:
    qs = [
        ("largest_jobs", "What teams ran the largest jobs on the reserved GPU pool?"),
        ("size_duration_dist", "Show the distribution of workload sizes and durations for jobs vs notebooks."),
        ("when_teams_use", "When do teams use the pool by US Eastern and IST time of day, including evening kick-offs and overnight runs?"),
        ("pool_full_shift", "How often was the pool at full or high capacity, and how much batch capacity could shift to off-peak hours?"),
        ("capacity_share", "What is each team's share of total GPU-hours versus their share during congested hours?"),
        ("admission_wait", "Which teams experienced the most modeled admission wait when the pool was full?"),
    ]
    items = [{"id": stable_id("sample", k), "question": [q]} for k, q in qs]
    return sorted(items, key=lambda x: x["id"])


def sql_snippets() -> dict:
    # Only helpers for the plain view g_daily_peaks; governed KPIs live in the Metric Views.
    filters = [
        {
            "id": stable_id("filter", "peaks_pool"),
            "display_name": "Whole-pool daily peaks",
            "sql": ["g_daily_peaks.dim = 'pool'"],
            "synonyms": ["pool peaks", "overall pool peak"],
        },
        {
            "id": stable_id("filter", "peaks_team"),
            "display_name": "Team daily peaks",
            "sql": ["g_daily_peaks.dim = 'team'"],
            "synonyms": ["peaks by team", "team concurrency"],
        },
        {
            "id": stable_id("filter", "peaks_use_case"),
            "display_name": "Use-case daily peaks",
            "sql": ["g_daily_peaks.dim = 'use_case'"],
            "synonyms": ["peaks by use case", "project peaks"],
        },
        {
            "id": stable_id("filter", "peaks_identity"),
            "display_name": "User daily peaks",
            "sql": ["g_daily_peaks.dim = 'identity'"],
            "synonyms": ["peaks by user", "individual peaks"],
        },
    ]
    measures = [
        {
            "id": stable_id("measure", "max_peak_nodes"),
            "alias": "max_peak_nodes",
            "display_name": "Max Peak Concurrent Nodes",
            "sql": ["MAX(g_daily_peaks.peak_nodes)"],
            "synonyms": ["highest concurrent nodes", "peak concurrency"],
        },
    ]
    return {
        "filters": sorted(filters, key=lambda x: x["id"]),
        "measures": sorted(measures, key=lambda x: x["id"]),
    }


def example_question_sqls() -> list[dict]:
    mv_w = tbl("mv_gpu_workloads")
    mv_p = tbl("mv_pool_capacity_hourly")
    mv_u = tbl("mv_gpu_usage_hourly")
    peaks = tbl("g_daily_peaks")

    examples = [
        (
            "largest_jobs_by_team",
            "What teams ran the largest jobs?",
            (
                f"SELECT team, "
                f"MEASURE(max_nodes) AS max_nodes, "
                f"ROUND(MEASURE(avg_nodes), 2) AS avg_nodes, "
                f"MEASURE(large_workload_count) AS jobs_4plus_nodes, "
                f"ROUND(MEASURE(large_workload_gpu_hours), 1) AS large_job_gpu_hours, "
                f"ROUND(MEASURE(max_gpu_hours_single_workload), 1) AS largest_single_job_gpu_hours, "
                f"ROUND(MEASURE(gpu_hours), 1) AS total_job_gpu_hours "
                f"FROM {mv_w} "
                f"WHERE workload = 'job' "
                f"GROUP BY ALL "
                f"ORDER BY max_nodes DESC, large_job_gpu_hours DESC"
            ),
            "Use mv_gpu_workloads filtered to workload = 'job' to rank teams by largest node size and multi-node job footprint.",
        ),
        (
            "size_and_duration_distribution",
            "Show the distribution of workload sizes and durations.",
            (
                f"SELECT workload, size_bucket_order, size_bucket, duration_bucket_order, duration_bucket, "
                f"MEASURE(workload_count) AS workloads, "
                f"ROUND(MEASURE(gpu_hours), 1) AS gpu_hours, "
                f"ROUND(MEASURE(p50_duration_hours), 2) AS p50_hours, "
                f"ROUND(MEASURE(p95_duration_hours), 2) AS p95_hours "
                f"FROM {mv_w} "
                f"GROUP BY ALL "
                f"ORDER BY workload, size_bucket_order, duration_bucket_order"
            ),
            "Use mv_gpu_workloads grouped by workload, size_bucket, and duration_bucket for size and duration distributions.",
        ),
        (
            "usage_by_time_band_et_ist",
            "When did teams use the pool by time of day?",
            (
                f"SELECT team, time_band_et, time_band_ist, "
                f"ROUND(MEASURE(gpu_hours), 1) AS gpu_hours, "
                f"ROUND(MEASURE(congested_gpu_hours), 1) AS congested_gpu_hours, "
                f"ROUND(100.0 * MEASURE(congested_share_pct), 1) AS congested_share_pct "
                f"FROM {mv_u} "
                f"GROUP BY ALL "
                f"ORDER BY team, gpu_hours DESC"
            ),
            "Use mv_gpu_usage_hourly for active occupancy by US Eastern and IST time bands.",
        ),
        (
            "kickoff_and_overnight_runs",
            "Which teams kick off workloads in the evening or morning, and which run overnight?",
            (
                f"SELECT team, workload, start_time_band_et, start_time_band_ist, ran_overnight_et, "
                f"MEASURE(workload_count) AS workloads, "
                f"ROUND(MEASURE(gpu_hours), 1) AS gpu_hours "
                f"FROM {mv_w} "
                f"GROUP BY ALL "
                f"ORDER BY gpu_hours DESC"
            ),
            "Use mv_gpu_workloads with start_time_band_et, start_time_band_ist, and ran_overnight_et for launch timing and overnight spans.",
        ),
        (
            "pool_saturation_and_shiftability",
            "How often was the pool full and could some workloads be shifted to off-peak hours?",
            (
                f"SELECT time_band_et, is_weekend_et, "
                f"MEASURE(total_hours) AS total_hours, "
                f"MEASURE(hours_reaching_full_capacity) AS full_hours, "
                f"ROUND(100.0 * MEASURE(pct_hours_reaching_full_capacity), 1) AS pct_hours_full, "
                f"ROUND(100.0 * MEASURE(pct_time_at_full_capacity), 1) AS pct_time_full, "
                f"ROUND(100.0 * MEASURE(pool_utilization_pct), 1) AS utilization_pct, "
                f"ROUND(MEASURE(avg_spare_nodes), 2) AS avg_spare_nodes, "
                f"ROUND(MEASURE(shiftable_job_gpu_hours), 1) AS shiftable_batch_gpu_hours, "
                f"ROUND(MEASURE(unused_gpu_hours), 1) AS off_peak_headroom_gpu_hours "
                f"FROM {mv_p} "
                f"GROUP BY ALL "
                f"ORDER BY is_weekend_et, pct_hours_full DESC"
            ),
            "Use mv_pool_capacity_hourly to compare full-capacity frequency and shiftable batch GPU-hours against spare off-peak headroom.",
        ),
        (
            "team_capacity_share_and_peak_concentration",
            "What share of pool capacity and congested-hour capacity does each team use?",
            (
                f"WITH team_totals AS ("
                f"SELECT team, "
                f"MEASURE(gpu_hours) AS gpu_hours, "
                f"MEASURE(congested_gpu_hours) AS congested_gpu_hours, "
                f"MEASURE(job_gpu_hours) AS job_gpu_hours, "
                f"MEASURE(notebook_gpu_hours) AS notebook_gpu_hours, "
                f"MEASURE(distinct_users) AS distinct_users "
                f"FROM {mv_u} "
                f"GROUP BY ALL"
                f") "
                f"SELECT team, "
                f"ROUND(gpu_hours, 1) AS gpu_hours, "
                f"ROUND(100.0 * gpu_hours / NULLIF(SUM(gpu_hours) OVER (), 0), 1) AS share_of_used_pct, "
                f"ROUND(congested_gpu_hours, 1) AS congested_gpu_hours, "
                f"ROUND(100.0 * congested_gpu_hours / NULLIF(SUM(congested_gpu_hours) OVER (), 0), 1) AS share_of_congested_pct, "
                f"ROUND(100.0 * congested_gpu_hours / NULLIF(gpu_hours, 0), 1) AS team_congested_affinity_pct, "
                f"ROUND(job_gpu_hours, 1) AS job_gpu_hours, "
                f"ROUND(notebook_gpu_hours, 1) AS notebook_gpu_hours, "
                f"distinct_users "
                f"FROM team_totals "
                f"ORDER BY gpu_hours DESC"
            ),
            "Always compute MEASURE() aggregates in a CTE before computing share-of-total percentages with window functions.",
        ),
        (
            "top_users_capacity_balance",
            "Which individual users account for the largest share of pool capacity and congested-hour usage?",
            (
                f"WITH user_totals AS ("
                f"SELECT identity, team, use_case, "
                f"MEASURE(gpu_hours) AS gpu_hours, "
                f"MEASURE(congested_gpu_hours) AS congested_gpu_hours, "
                f"MEASURE(job_gpu_hours) AS job_gpu_hours, "
                f"MEASURE(notebook_gpu_hours) AS notebook_gpu_hours "
                f"FROM {mv_u} "
                f"GROUP BY ALL"
                f") "
                f"SELECT identity, team, use_case, "
                f"ROUND(gpu_hours, 1) AS gpu_hours, "
                f"ROUND(100.0 * gpu_hours / NULLIF(SUM(gpu_hours) OVER (), 0), 1) AS share_of_used_pct, "
                f"ROUND(congested_gpu_hours, 1) AS congested_gpu_hours, "
                f"ROUND(100.0 * congested_gpu_hours / NULLIF(SUM(congested_gpu_hours) OVER (), 0), 1) AS share_of_congested_pct, "
                f"ROUND(job_gpu_hours, 1) AS job_gpu_hours, "
                f"ROUND(notebook_gpu_hours, 1) AS notebook_gpu_hours "
                f"FROM user_totals "
                f"ORDER BY gpu_hours DESC "
                f"LIMIT 20"
            ),
            "Compute user capacity concentration via a CTE over mv_gpu_usage_hourly so share denominators stay exact.",
        ),
        (
            "admission_wait_by_team",
            "Which teams experienced the most admission wait when the pool was full?",
            (
                f"SELECT team, "
                f"MEASURE(workload_count) AS job_runs, "
                f"MEASURE(queued_workloads) AS queued_runs, "
                f"ROUND(100.0 * MEASURE(queued_rate_pct), 1) AS queued_rate_pct, "
                f"ROUND(MEASURE(wait_minutes), 1) AS total_wait_minutes, "
                f"ROUND(MEASURE(avg_wait_minutes_when_queued), 1) AS avg_wait_minutes_when_queued, "
                f"ROUND(MEASURE(wait_gpu_hours), 1) AS wait_gpu_hours, "
                f"ROUND(100.0 * MEASURE(wait_to_run_ratio), 1) AS wait_to_run_pct "
                f"FROM {mv_w} "
                f"WHERE workload = 'job' "
                f"GROUP BY ALL "
                f"ORDER BY wait_gpu_hours DESC"
            ),
            "Use mv_gpu_workloads filtered to workload = 'job' for Kueue-style admission wait metrics.",
        ),
        (
            "daily_peak_concurrency_by_team",
            "What were the highest concurrent node peaks per team and how often did a team hold half the pool?",
            (
                f"SELECT key AS team, "
                f"MAX(peak_nodes) AS max_concurrent_nodes, "
                f"MAX(peak_share_of_pool_pct) AS max_share_of_pool_pct, "
                f"COUNT(*) AS active_days, "
                f"SUM(CASE WHEN peak_nodes >= 10 THEN 1 ELSE 0 END) AS days_at_50pct_or_more "
                f"FROM {peaks} "
                f"WHERE dim = 'team' "
                f"GROUP BY key "
                f"ORDER BY max_concurrent_nodes DESC, days_at_50pct_or_more DESC"
            ),
            "Filter g_daily_peaks by dim and always aggregate peak_nodes with MAX, never SUM.",
        ),
    ]
    items = [
        {
            "id": stable_id("example", k),
            "question": [q],
            "sql": [sql],
            "usage_guidance": [guidance],
        }
        for k, q, sql, guidance in examples
    ]
    return sorted(items, key=lambda x: x["id"])


def text_instructions() -> list[dict]:
    # Kept under 2,000 chars: global disambiguation, caveats, and summary tone only.
    content = "\n".join([
        "## PURPOSE",
        "- Help FinOps and platform admins analyze utilization, scheduling efficiency, and capacity balance on the flat 20-node (160 GPU) reserved AIR 8xH100 pool.",
        "- Assume FinOps and GPU-scheduling fluency.",
        "",
        "## DISAMBIGUATION",
        "- Default time of day is US Eastern (America/New_York). Some teams operate in India (Asia/Kolkata, IST). Check time_band_ist with time_band_et before treating US-Eastern overnight runs as off-peak or shiftable batch work.",
        "- 'Congested' means hours reaching at least 80% peak concurrency (16+ of 20 nodes); 'full capacity' means 20 of 20 nodes.",
        "",
        "## DATA QUALITY NOTES",
        "- The reservation is billed flat at 20 nodes every hour. Modeled admission wait (wait_minutes, wait_gpu_hours) captures aggregate queue pressure above 20 nodes, while wait assigned to an individual job is approximate.",
        "- The last 24 to 48 hours often run low because audit and billing records arrive late.",
        "- '(no team)', '(no use case)', and '(none found)' are unattributed usage; mention team_basis or use_case_basis when that share is material.",
        "",
        "## CONSTRAINTS",
        "- Never sum peak_nodes across days or across entities; each entity peaks at its own instant.",
        "- Always compute MEASURE() in a CTE before applying window functions (OVER).",
        "",
        "## Instructions you must follow when providing summaries",
        "- Use neutral, constructive FinOps language. Describe high usage concentration as capacity share, peak-window footprint, or utilization balance, and emphasize scheduling opportunities rather than blaming teams or users.",
        "- State the US Eastern date range used, and note when interactive notebooks or IST work hours affect shiftability.",
        "- Round percentages and GPU-hours to one decimal place.",
    ])
    return [{"id": stable_id("text", "global"), "content": [content]}]


def build() -> dict:
    return {
        "version": 2,
        "config": {
            "sample_questions": sample_questions(),
        },
        "data_sources": data_sources(),
        "instructions": {
            "example_question_sqls": example_question_sqls(),
            "sql_snippets": sql_snippets(),
            "text_instructions": text_instructions(),
        },
    }


def render() -> str:
    return json.dumps(build(), indent=2) + "\n"


def main(argv: list[str] | None = None) -> int:
    text = render()
    if argv and argv[0] == "--check":
        if not OUT.exists() or OUT.read_text() != text:
            print(f"{OUT} is out of date: run build_genie_space.py", file=sys.stderr)
            return 1
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f"Wrote {OUT} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
