"""Build src/air_gpu_usage.lvdash.json from utils/billing/reserved_gpu_dashboard.sql.

    python3 bundles/workspace-notebooks/build_dashboard.py           # rewrite the dashboard JSON
    python3 bundles/workspace-notebooks/build_dashboard.py --check   # exit 1 if it's out of date

The SQL file is the single source of the datasets (each statement also runs on its own in the SQL editor). The
datasets read the stage tables that the notebook utils/billing/reserved_gpu_attribution.sql builds, so the dashboard
shows the notebook's numbers. This script wraps the statements with the dashboard's parameters, pages and widgets.
Edit the SQL or the layout below, rebuild, and commit both. The offline test fails if the committed JSON doesn't
match a fresh build. Stdlib only.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SQL = HERE.parents[1] / "utils" / "billing" / "reserved_gpu_dashboard.sql"
OUT = HERE / "src" / "air_gpu_usage.lvdash.json"

# Every dataset has these parameters: keyword, display name, data type, default. The defaults are placeholders.
# deploy.py replaces them with --var catalog=<catalog> --var schema=<schema>: the scratch schema of the notebook.
PARAMS = [("catalog", "Catalog", "STRING", "main"), ("schema", "Schema", "STRING", "default")]

# Output columns of each dataset, in the order of its final SELECT (the offline test checks them against the SQL).
COLUMNS = {
    "reservation": ["split_by", "day", "part", "gpu_hours", "reservation_gpu_hours", "share_pct"],
    "usage": ["day", "workload", "team", "team_basis", "use_case", "use_case_basis", "policy_id", "identity",
              "gpu_hours", "dbus"],
    "peaks": ["day", "dim", "key", "peak_nodes", "peak_at", "reserved_nodes"],
    "job_wait": ["month", "team", "counted_gpu_hours", "wait_gpu_hours", "kept_gpu_hours", "runs_with_wait"],
}

NOT_USED = "`part` = '(not used)'"
USED = "`part` != '(not used)'"
BY_TEAM = "`split_by` = 'team'"
BY_USE_CASE = "`split_by` = 'use case'"


def datasets() -> dict[str, tuple[str, str]]:
    """name -> (title, statement) for each `-- DATASET <name>: <title>` block of the SQL file."""
    out = {}
    for block in re.split(r"(?m)^-- DATASET ", SQL.read_text())[1:]:
        head, _, body = block.partition("\n")
        name, _, title = head.partition(":")
        out[name.strip()] = (title.strip(), body.strip().rstrip(";"))
    return out


def measure(column: str, agg: str = "SUM") -> tuple[str, str]:
    """(field name, expression) of an aggregate over a dataset column."""
    return f"{agg.lower()}({column})", f"{agg}(`{column}`)"


def field(name: str, expression: str | None = None) -> dict:
    return {"name": name, "expression": expression or f"`{name}`"}


def query(ds: str, fields: list[dict], filters: list[str] | None = None, name: str = "main_query") -> dict:
    q: dict = {"datasetName": ds, "fields": fields, "disaggregated": False}
    if filters:
        q["filters"] = [{"expression": f} for f in filters]
    return {"name": name, "query": q}


def frame(title: str, description: str | None = None) -> dict:
    f: dict = {"showTitle": True, "title": title}
    if description:
        f.update(showDescription=True, description=description)
    return f


def counter(ds: str, name: str, title: str, m: tuple[str, str], label: str, filters: list[str] | None = None,
            description: str | None = None) -> dict:
    return {
        "name": name,
        "queries": [query(ds, [field(*m)], filters)],
        "spec": {"version": 2, "widgetType": "counter",
                 "encodings": {"value": {"fieldName": m[0], "displayName": label}},
                 "frame": frame(title, description)},
    }


def bar_over_time(ds: str, name: str, title: str, m: tuple[str, str], y_label: str,
                  color: str | None = None, color_label: str | None = None, x: str = "day", x_label: str = "Day",
                  filters: list[str] | None = None, description: str | None = None) -> dict:
    fields = [field(x)] + ([field(color)] if color else []) + [field(*m)]
    encodings: dict = {
        "x": {"fieldName": x, "displayName": x_label, "scale": {"type": "temporal"}},
        "y": {"fieldName": m[0], "displayName": y_label, "scale": {"type": "quantitative"}}}
    if color:
        encodings["color"] = {"fieldName": color, "displayName": color_label, "scale": {"type": "categorical"}}
    return {
        "name": name,
        "queries": [query(ds, fields, filters)],
        "spec": {"version": 3, "widgetType": "bar", "encodings": encodings, "frame": frame(title, description)},
    }


def bar_by(ds: str, name: str, title: str, x: str, x_label: str, m: tuple[str, str], y_label: str,
           color: str | None = None, color_label: str | None = None, filters: list[str] | None = None,
           description: str | None = None) -> dict:
    fields = [field(x)] + ([field(color)] if color and color != x else []) + [field(*m)]
    encodings: dict = {
        "x": {"fieldName": x, "displayName": x_label, "scale": {"type": "categorical", "sort": {"by": "y-reversed"}}},
        "y": {"fieldName": m[0], "displayName": y_label, "scale": {"type": "quantitative"}}}
    if color:
        encodings["color"] = {"fieldName": color, "displayName": color_label, "scale": {"type": "categorical"}}
    return {
        "name": name,
        "queries": [query(ds, fields, filters)],
        "spec": {"version": 3, "widgetType": "bar", "encodings": encodings, "frame": frame(title, description)},
    }


def pivot(ds: str, name: str, title: str, rows: list[tuple[str, str]], columns: list[tuple[str, str]],
          cells: list[tuple[tuple[str, str], str]], filters: list[str] | None = None,
          description: str | None = None) -> dict:
    return {
        "name": name,
        "queries": [query(ds, [field(f) for f, _ in rows + columns] + [field(*m) for m, _ in cells], filters)],
        "spec": {"version": 3, "widgetType": "pivot",
                 "encodings": {
                     "rows": [{"fieldName": f, "displayName": d} for f, d in rows],
                     "columns": [{"fieldName": f, "displayName": d} for f, d in columns],
                     "cell": {"type": "multi-cell",
                              "fields": [{"fieldName": m[0], "cellType": "text", "displayName": d} for m, d in cells]}},
                 "frame": frame(title, description)},
    }


def text(name: str, markdown: str) -> dict:
    return {"name": name, "multilineTextboxSpec": {"lines": [line + "\n" for line in markdown.strip().splitlines()]}}


def filter_widgets(page: str, ds: str, fields: list[tuple[str, str]]) -> list[tuple[dict, int, int]]:
    """(widget, width, height): the catalog and schema parameters of the page's dataset, then its field filters."""
    out = []
    for keyword, title, _, _ in PARAMS:
        qname = f"{page}_param_{keyword}"
        out.append(({"name": qname,
                     "queries": [{"name": qname, "query": {"datasetName": ds, "disaggregated": False,
                                                           "parameters": [{"name": keyword, "keyword": keyword}]}}],
                     "spec": {"version": 2, "widgetType": "filter-text-entry",
                              "encodings": {"fields": [{"parameterName": keyword, "queryName": qname}]},
                              "frame": frame(title)}}, 1, 1))
    for col, title in fields:
        qname = f"{page}_filter_{col}"
        out.append(({"name": qname,
                     "queries": [query(ds, [field(col), field(f"{col}_associativity",
                                                              "COUNT_IF(`associative_filter_predicate_group`)")],
                                       name=qname)],
                     "spec": {"version": 2, "widgetType": "filter-multi-select",
                              "encodings": {"fields": [{"fieldName": col, "displayName": title, "queryName": qname}]},
                              "frame": frame(title)}}, 1, 1))
    return out


def layout(page: str, ds: str, fields: list[tuple[str, str]], rows: list[list[tuple[dict, int, int]]]) -> list[dict]:
    """Place the filters, then rows of (widget, width, height), on the 6-column grid, top to bottom."""
    items, y = [], 0
    for row in [filter_widgets(page, ds, fields)] + rows:
        x, h = 0, 0
        for widget, w, wh in row:
            if x + w > 6:
                x, y = 0, y + h
                h = 0
            items.append({"widget": widget, "position": {"x": x, "y": y, "width": w, "height": wh}})
            x, h = x + w, max(h, wh)
        y += h
    return items


RESERVATION = """
## Who used the reservation
The reservation is flat: the same number of GPUs for every hour. This page divides it into the part that each team
or use case used and the part that nobody used. A team gets a share only for the time that its job runs and
notebook sessions were on the nodes. The time that a job run waits for a free node is not in its share.
The numbers come from the tables of the notebook `utils/billing/reserved_gpu_attribution`. Run the notebook again to
refresh them. **Catalog** and **Schema** are the scratch schema of the notebook.
"""

USAGE = """
## Reserved GPU-hours by team, use case, workload and usage policy
GPU-hours are the time on the nodes multiplied by the GPUs. A job run or a notebook session with no team, use case
or policy shows as `(no team)`, `(no use case)` or `(none found)`. The **Attribution quality** page shows how the
notebook found each one.
"""

PEAKS = """
## Peak nodes per day
A peak is the largest number of nodes that were held at one moment of the day. The pool cannot hold more nodes than
the reservation has, so the pool peak is never above **Reserved nodes**. The peaks of the teams, use cases and users
occur at different moments, so they can add up to more than the pool peak.
"""

QUALITY = """
## How each GPU-hour got its team and use case
- **Use case basis**: `policy use case` = the usage policy maps to one use case. `only use case of user` = the
  user is in one use case. `user in several use cases`, `user not in sheet` and `no identity` have no use case.
- **Team basis**: the same rule for teams.
"""

WAIT = """
## Wait time taken out of the job runs
The Jobs execution time of a job run starts when the run is submitted. If no node is free, the run waits. The
notebook removes that time, so that a team is not charged for nodes that it did not have. **Counted** is the time
before the correction, **Wait** is the time that the correction removed, and **Kept** is the time on the nodes.
"""


def build() -> dict:
    sets = datasets()
    gpu, share = measure("gpu_hours"), measure("share_pct")
    peak = measure("peak_nodes", "MAX")
    out_datasets = [{
        "name": name,
        "displayName": title,
        "queryLines": [line + "\n" for line in statement.splitlines()],
        "parameters": [{"displayName": display, "keyword": keyword, "dataType": dtype,
                        "defaultSelection": {"values": {"dataType": dtype, "values": [{"value": default}]}}}
                       for keyword, display, dtype, default in PARAMS],
    } for name, (title, statement) in sets.items()]

    reservation = layout("reservation", "reservation", [], [
        [(text("reservation_intro", RESERVATION), 6, 3)],
        [(counter("reservation", "reservation_total", "The reservation", measure("reservation_gpu_hours"), "GPU-hours",
                  [BY_TEAM, NOT_USED]), 2, 2),
         (counter("reservation", "reservation_used", "Used", gpu, "GPU-hours", [BY_TEAM, USED]), 2, 2),
         (counter("reservation", "reservation_used_pct", "Used, % of the reservation", share, "%",
                  [BY_TEAM, USED]), 2, 2)],
        [(bar_over_time("reservation", "reservation_by_team_time", "The reservation per day, by team", gpu,
                        "GPU-hours", "part", "Team", filters=[BY_TEAM],
                        description="Each day adds up to the reservation of that day."), 6, 6)],
        [(bar_by("reservation", "reservation_by_team", "Share of the reservation by team", "part", "Team", share,
                 "% of the reservation", filters=[BY_TEAM]), 3, 6),
         (pivot("reservation", "reservation_team_pivot", "GPU-hours and share by team", [("part", "Team")],
                [("split_by", "Split by")], [(gpu, "GPU-hours"), (share, "% of the reservation")],
                filters=[BY_TEAM]), 3, 6)],
        [(bar_by("reservation", "reservation_by_use_case", "Share of the reservation by use case", "part", "Use case",
                 share, "% of the reservation", filters=[BY_USE_CASE, USED]), 3, 7),
         (pivot("reservation", "reservation_use_case_pivot", "GPU-hours and share by use case", [("part", "Use case")],
                [("split_by", "Split by")], [(gpu, "GPU-hours"), (share, "% of the reservation")],
                filters=[BY_USE_CASE]), 3, 7)],
    ])
    usage = layout("usage", "usage", [("team", "Team"), ("use_case", "Use case"), ("workload", "Workload"),
                                      ("policy_id", "Usage policy")], [
        [(text("usage_intro", USAGE), 6, 2)],
        [(counter("usage", "usage_total", "Reserved GPU-hours", gpu, "GPU-hours"), 2, 2),
         (counter("usage", "usage_jobs", "Jobs", gpu, "GPU-hours", ["`workload` = 'job'"]), 2, 2),
         (counter("usage", "usage_notebooks", "Notebooks", gpu, "GPU-hours", ["`workload` = 'notebook'"]), 2, 2)],
        [(bar_over_time("usage", "usage_by_team", "GPU-hours per day by team", gpu, "GPU-hours", "team", "Team"), 6, 6)],
        [(bar_over_time("usage", "usage_by_use_case", "GPU-hours per day by use case", gpu, "GPU-hours", "use_case",
                        "Use case"), 3, 6),
         (bar_over_time("usage", "usage_by_workload", "GPU-hours per day: jobs and notebooks", gpu, "GPU-hours",
                        "workload", "Workload"), 3, 6)],
        [(bar_by("usage", "usage_by_policy", "GPU-hours by usage policy", "policy_id", "Usage policy", gpu, "GPU-hours",
                 "workload", "Workload"), 6, 7)],
        [(pivot("usage", "usage_pivot", "GPU-hours by team, use case and usage policy",
                [("team", "Team"), ("use_case", "Use case"), ("policy_id", "Usage policy")],
                [("workload", "Workload")], [(gpu, "GPU-hours")]), 6, 10)],
        [(pivot("usage", "usage_user_pivot", "GPU-hours by user", [("identity", "User"), ("team", "Team")],
                [("workload", "Workload")], [(gpu, "GPU-hours")]), 6, 8)],
    ])
    peaks = layout("peaks", "peaks", [], [
        [(text("peaks_intro", PEAKS), 6, 2)],
        [(counter("peaks", "peaks_reserved", "Reserved nodes", measure("reserved_nodes", "MAX"), "Nodes"), 3, 2),
         (counter("peaks", "peaks_highest", "Highest pool peak", peak, "Nodes", ["`dim` = 'pool'"]), 3, 2)],
        [(bar_over_time("peaks", "peaks_pool", "Pool: peak nodes per day", peak, "Peak nodes",
                        filters=["`dim` = 'pool'"]), 6, 6)],
        [(bar_by("peaks", "peaks_by_team", "Highest peak by team", "key", "Team", peak, "Peak nodes",
                 filters=["`dim` = 'team'"]), 3, 6),
         (bar_by("peaks", "peaks_by_use_case", "Highest peak by use case", "key", "Use case", peak, "Peak nodes",
                 filters=["`dim` = 'use_case'"]), 3, 6)],
        [(pivot("peaks", "peaks_team_pivot", "Peak nodes per day by team", [("day", "Day")], [("key", "Team")],
                [(peak, "Peak nodes")], filters=["`dim` = 'team'"]), 6, 8)],
        [(pivot("peaks", "peaks_use_case_pivot", "Peak nodes per day by use case", [("key", "Use case")],
                [("day", "Day")], [(peak, "Peak nodes")], filters=["`dim` = 'use_case'"]), 6, 8)],
        [(bar_by("peaks", "peaks_by_user", "Highest peak by user", "key", "User", peak, "Peak nodes",
                 filters=["`dim` = 'identity'"]), 6, 6)],
    ])
    quality = layout("quality", "usage", [("team", "Team"), ("use_case", "Use case"), ("workload", "Workload")], [
        [(text("quality_intro", QUALITY), 6, 3)],
        [(bar_by("usage", "quality_use_case_basis", "GPU-hours by use case basis", "use_case_basis", "Use case basis",
                 gpu, "GPU-hours", "workload", "Workload"), 3, 6),
         (bar_by("usage", "quality_team_basis", "GPU-hours by team basis", "team_basis", "Team basis", gpu,
                 "GPU-hours", "workload", "Workload"), 3, 6)],
        [(bar_over_time("usage", "quality_use_case_basis_time", "GPU-hours per day by use case basis", gpu,
                        "GPU-hours", "use_case_basis", "Use case basis"), 6, 6)],
        [(pivot("usage", "quality_pivot", "GPU-hours by workload, use case basis and team basis",
                [("workload", "Workload"), ("use_case_basis", "Use case basis")], [("team_basis", "Team basis")],
                [(gpu, "GPU-hours")]), 6, 7)],
    ])
    wait_m, kept_m, counted_m = measure("wait_gpu_hours"), measure("kept_gpu_hours"), measure("counted_gpu_hours")
    wait = layout("wait", "job_wait", [("team", "Team")], [
        [(text("wait_intro", WAIT), 6, 2)],
        [(counter("job_wait", "wait_counted", "Counted", counted_m, "GPU-hours"), 2, 2),
         (counter("job_wait", "wait_removed", "Wait", wait_m, "GPU-hours"), 2, 2),
         (counter("job_wait", "wait_kept", "Kept", kept_m, "GPU-hours"), 2, 2)],
        [(bar_over_time("job_wait", "wait_by_month", "Wait GPU-hours per month by team", wait_m, "GPU-hours", "team",
                        "Team", x="month", x_label="Month"), 3, 6),
         (bar_by("job_wait", "wait_by_team", "Wait GPU-hours by team", "team", "Team", wait_m, "GPU-hours"), 3, 6)],
        [(pivot("job_wait", "wait_pivot", "Job GPU-hours by team: counted, wait and kept", [("team", "Team")],
                [("month", "Month")], [(counted_m, "Counted"), (wait_m, "Wait"), (kept_m, "Kept")]), 6, 7)],
    ])
    return {"datasets": out_datasets,
            "pages": [{"name": "reservation", "displayName": "Share of the reservation", "layout": reservation},
                      {"name": "usage", "displayName": "Usage", "layout": usage},
                      {"name": "peaks", "displayName": "Peak nodes", "layout": peaks},
                      {"name": "quality", "displayName": "Attribution quality", "layout": quality},
                      {"name": "wait", "displayName": "Job wait", "layout": wait}]}


def render() -> str:
    return json.dumps(build(), indent=2) + "\n"


def main(argv: list[str]) -> int:
    new = render()
    if "--check" in argv:
        if not OUT.exists() or OUT.read_text() != new:
            print(f"{OUT.relative_to(HERE.parents[1])} is out of date: run {Path(__file__).name}", file=sys.stderr)
            return 1
        return 0
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(new)
    print(f"wrote {OUT.relative_to(HERE.parents[1])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
