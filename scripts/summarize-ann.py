#!/usr/bin/env python3
"""Summarize evaluate_ann JSONL, compare layouts, and read phase trace logs."""

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def percentile(values, fraction):
    """Nearest-rank percentile; no interpolation between observations."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def load_rows(path):
    rows = []
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            latency = row["wall_ms"]
            if not isinstance(latency, (int, float)) or not math.isfinite(latency) or latency < 0:
                raise ValueError(f"{path}:{line_number}: invalid wall_ms")
            recall = row.get("recall")
            if recall is not None and (not math.isfinite(recall) or not 0 <= recall <= 1):
                raise ValueError(f"{path}:{line_number}: invalid recall")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no result rows")
    return rows


def configuration(row):
    return (
        row["execution"], row.get("metric"), row.get("generation"), row["top_k"],
        row["nprobe"], row["candidate_limit"], row.get("source_root_override"),
    )


def summarize(path, rows):
    groups = defaultdict(list)
    for row in rows:
        groups[configuration(row)].append(row)
    results = []
    for key, group in groups.items():
        execution, metric, generation, top_k, nprobe, candidate_limit, override = key
        latencies = [row["wall_ms"] for row in group]
        recalls = [row["recall"] for row in group if row.get("recall") is not None]
        result = {
            "input": str(path), "execution": execution, "metric": metric,
            "generation": generation, "top_k": top_k, "nprobe": nprobe,
            "candidate_limit": candidate_limit, "source_root_override": override,
            "queries": len(group), "unique_queries": len({row["query"] for row in group}),
            "recall_queries": len(recalls),
            "recall_mean": statistics.fmean(recalls) if recalls else None,
            "p50_ms": percentile(latencies, 0.50),
            "p95_ms": percentile(latencies, 0.95),
            "p99_ms": percentile(latencies, 0.99),
            "mean_ms": statistics.fmean(latencies),
            "serial_qps": len(group) * 1000 / sum(latencies) if sum(latencies) else None,
        }
        for plane in ("source", "index"):
            io = [row[f"{plane}_io"] for row in group]
            result[f"mean_{plane}_bytes"] = statistics.fmean(value["bytes_read"] for value in io)
            result[f"mean_{plane}_gets"] = statistics.fmean(
                value["object_gets"] + value["range_gets"] for value in io
            )
        ann_keys = sorted({field for row in group for field in (row.get("ann") or {})})
        for field in ann_keys:
            result[f"mean_ann_{field}"] = statistics.fmean(
                (row.get("ann") or {}).get(field, 0) for row in group
            )
        timing_keys = sorted({field for row in group for field in row.get("call_time_sum_ms", {})})
        for field in timing_keys:
            result[f"mean_call_time_sum_ms_{field}"] = statistics.fmean(
                row.get("call_time_sum_ms", {}).get(field, 0) for row in group
            )
        results.append(result)
    return results


def comparison_key(row):
    return (row.get("generation"), row["execution"], row.get("metric"), row["top_k"],
            row["nprobe"], row["candidate_limit"], row["query"])


def compare_layouts(inputs):
    """Same generation and query/configuration must preserve the full hit list."""
    baselines = defaultdict(list)
    for path, rows in inputs:
        for row in rows:
            if row.get("generation") and not row.get("source_root_override"):
                baselines[comparison_key(row)].append((path, row))
    comparisons = 0
    unmatched = 0
    mismatches = []
    for path, rows in inputs:
        for row in rows:
            if not row.get("source_root_override"):
                continue
            baseline = baselines.get(comparison_key(row), [])
            if not baseline:
                unmatched += 1
            for baseline_path, expected in baseline:
                comparisons += 1
                if row["hits"] != expected["hits"]:
                    mismatches.append({
                        "baseline": str(baseline_path), "override": str(path),
                        "query": row["query"], "nprobe": row["nprobe"],
                        "candidate_limit": row["candidate_limit"],
                        "expected_hits": expected["hits"], "actual_hits": row["hits"],
                    })
    return {"comparisons": comparisons, "unmatched_override_rows": unmatched,
            "mismatch_count": len(mismatches), "mismatches": mismatches}


def summarize_phases(path, skip):
    pattern = re.compile(r'phase="([^"]+)"\s+elapsed_us=(\d+)')
    queries = []
    current = None
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        match = pattern.search(line)
        if not match:
            continue
        phase, elapsed = match.groups()
        if phase == "planning":
            if current is not None:
                raise ValueError(f"{path}:{line_number}: previous query has no projection event")
            current = {}
        if current is None or phase in current:
            raise ValueError(f"{path}:{line_number}: unpaired or duplicate phase event")
        current[phase] = int(elapsed) / 1000
        if phase == "projection":
            queries.append(current)
            current = None
    if current is not None:
        raise ValueError(f"{path}: final query has no projection event")
    selected = queries[skip:]
    if not selected:
        raise ValueError(f"{path}: no completed queries after skipping {skip}")
    fields = list(dict.fromkeys(phase for query in selected for phase in query))
    total = statistics.fmean(sum(query.values()) for query in selected)
    phases = []
    for field in fields:
        mean = statistics.fmean(query.get(field, 0) for query in selected)
        phases.append({"phase": field, "mean_ms": mean,
                       "percent_of_measured_phases": mean * 100 / total if total else None,
                       "queries_with_phase": sum(field in query for query in selected)})
    return {"input": str(path), "completed_queries": len(queries), "skipped": skip,
            "queries": len(selected), "mean_measured_phase_ms": total, "phases": phases,
            "note": "Phase sums exclude uninstrumented gaps; exact scans have no scan phase."}


def write_report(prefix, report):
    json_path = Path(f"{prefix}.json")
    csv_path = Path(f"{prefix}.csv")
    for path in (json_path, csv_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    with json_path.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    fields = list(dict.fromkeys(key for row in report["summaries"] for key in row))
    with csv_path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(report["summaries"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path, help="evaluate_ann JSONL files")
    parser.add_argument("--output-prefix", type=Path, help="create PREFIX.json and PREFIX.csv")
    parser.add_argument("--phase-log", action="append", type=Path, default=[])
    parser.add_argument("--phase-skip", type=int, default=0, help="initial warmup queries to skip in EACH phase log")
    args = parser.parse_args()
    if args.phase_skip < 0:
        parser.error("--phase-skip must be nonnegative")
    inputs = [(path, load_rows(path)) for path in args.results]
    report = {
        "quantile_method": "nearest_rank",
        "grouping": "per input file, execution, metric, generation, top_k, nprobe, candidate_limit, source_root_override",
        "summaries": [summary for path, rows in inputs for summary in summarize(path, rows)],
        "layout_comparison": compare_layouts(inputs),
        "phase_logs": [summarize_phases(path, args.phase_skip) for path in args.phase_log],
        "timing_note": "call_time_sum_ms adds overlapping async calls; it is not phase wall time or CPU time.",
    }
    if args.output_prefix:
        write_report(args.output_prefix, report)
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(report["layout_comparison"]["mismatch_count"] != 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(2)
