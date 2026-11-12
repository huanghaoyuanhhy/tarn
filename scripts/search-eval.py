#!/usr/bin/env python3
"""Prepare vector-search fixtures and check Tarn against an independent f64 oracle."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "sift-128-euclidean": "l2",
    "glove-100-angular": "cosine",
    "fashion-mnist-784-euclidean": "l2",
    "gist-960-euclidean": "l2",
}
PROJECTION = ["ordinal", "tenant_id", "label"]
# f32 accumulation differs from the independent f64 calculation. Report any
# ranking differences accepted under this tolerance separately from exact ties.
RTOL, ATOL = 2e-6, 2e-6


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(dataset, directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{dataset}.hdf5"
    if not path.exists():
        url = f"https://ann-benchmarks.com/{dataset}.hdf5"
        partial = path.with_suffix(".hdf5.partial")
        print(f"Downloading {url}", flush=True)
        urllib.request.urlretrieve(url, partial)
        partial.replace(path)
    # Reject a partial download or an HTML error page before using the cache.
    with h5py.File(path) as source:
        for name in ("train", "test", "neighbors", "distances"):
            if name not in source:
                raise ValueError(f"{path}: missing HDF5 dataset {name}")
    return path


def scalar_columns(ids):
    """Deterministic metadata; independent of vector values and query scores."""
    return {
        "ordinal": ids,
        "tenant_id": ids % 10,
        "label": np.array(
            [None if i % 7 == 0 else ("alpha" if i % 3 == 0 else "beta") for i in ids],
            dtype=object,
        ),
    }


def filters(ids, size):
    """Explicit SQL-TRUE masks, including UNKNOWN under NOT, for fixed cases."""
    def cmp(field, op, value=None):
        result = {"field": field, "op": op}
        if value is not None:
            result["value"] = value
        return result

    present = ids % 7 != 0
    alpha = present & (ids % 3 == 0)
    bound = max(1, size // 20)
    return {
        "all": (None, np.ones(len(ids), dtype=bool)),
        "tenant": (cmp("tenant_id", "eq", 3), ids % 10 == 3),
        "range": (cmp("ordinal", "lt", bound), ids < bound),
        "and": ({"and": [cmp("tenant_id", "in", [1, 3]), cmp("ordinal", "gte", size // 2)]},
                np.isin(ids % 10, [1, 3]) & (ids >= size // 2)),
        "or": ({"or": [cmp("label", "eq", "alpha"), cmp("ordinal", "lt", 3)]},
               alpha | (ids < 3)),
        "not": ({"not": cmp("label", "eq", "alpha")}, present & ~alpha),
        "null": (cmp("label", "is_null"), ~present),
        "not_null": (cmp("label", "is_not_null"), present),
        "none": (cmp("ordinal", "lt", 0), ids < 0),
        "few": (cmp("ordinal", "lt", 2), ids < 2),
    }


def scores(base, query, metric):
    """Use actual f32 inputs, direct L2 differences and bounded f64 chunks."""
    query = np.asarray(query, dtype=np.float32).astype(np.float64)
    result = np.empty(len(base), dtype=np.float64)
    qnorm = np.linalg.norm(query)
    for start in range(0, len(base), 8192):
        vectors = np.asarray(base[start:start + 8192], dtype=np.float64)
        if metric == "l2":
            delta = vectors - query
            values = np.einsum("ij,ij->i", delta, delta)
        else:
            values = np.einsum("ij,j->i", vectors, query)
            if metric == "cosine":
                denominator = np.linalg.norm(vectors, axis=1) * qnorm
                values = np.divide(values, denominator, out=np.zeros_like(values), where=denominator != 0)
        result[start:start + len(vectors)] = values
    return result


def nearest(values, mask, metric, k):
    ids = np.flatnonzero(mask)
    cost = values[ids] if metric == "l2" else -values[ids]
    if len(ids) > k:
        boundary = np.partition(cost, k - 1)[k - 1]
        keep = cost <= boundary
        ids, cost = ids[keep], cost[keep]
    # Physical rows are in original ordinal order, matching Tarn's tie break.
    return ids[np.lexsort((ids, cost))[:k]]


def write_parquet(base, directory, file_rows, group_rows):
    def field(name, typ, identity, nullable=False):
        return pa.field(name, typ, nullable=nullable,
                        metadata={b"PARQUET:field_id": str(identity).encode()})

    schema = pa.schema([
        field("id", pa.string(), 1),
        field("ordinal", pa.int64(), 2),
        field("tenant_id", pa.int64(), 3),
        field("label", pa.string(), 4, True),
        field("embedding", pa.list_(field("element", pa.float32(), 6)), 5),
    ])
    directory.mkdir()
    files = []
    for part, start in enumerate(range(0, len(base), file_rows)):
        vectors = base[start:start + file_rows]
        ids = np.arange(start, start + len(vectors), dtype=np.int64)
        columns = scalar_columns(ids)
        offsets = pa.array(np.arange(len(vectors) + 1, dtype=np.int32) * base.shape[1])
        array = pa.ListArray.from_arrays(offsets, pa.array(vectors.reshape(-1)), type=schema.field("embedding").type)
        table = pa.Table.from_arrays([
            pa.array([str(i) for i in ids]), pa.array(ids),
            pa.array(columns["tenant_id"]), pa.array(columns["label"], type=pa.string()), array,
        ], schema=schema)
        path = directory / f"part-{part:05}.parquet"
        pq.write_table(table, path, compression="snappy", row_group_size=group_rows,
                       use_compliant_nested_type=True, write_statistics=True)
        statistics = {"lower_bounds": {}, "upper_bounds": {}, "null_counts": {}}
        for identity, name in [(2, "ordinal"), (3, "tenant_id"), (4, "label")]:
            present = [v.item() if isinstance(v, np.generic) else v for v in columns[name] if v is not None]
            key = str(identity)
            statistics["null_counts"][key] = len(ids) - len(present)
            if present:
                statistics["lower_bounds"][key] = min(present)
                statistics["upper_bounds"][key] = max(present)
        files.append({"path": f"data/{path.name}", "file_size_in_bytes": path.stat().st_size,
                      "record_count": len(ids), "statistics": statistics})
    return {"fields": [
        {"id": 1, "name": "id", "type": "string", "nullable": False},
        {"id": 2, "name": "ordinal", "type": "int64", "nullable": False},
        {"id": 3, "name": "tenant_id", "type": "int64", "nullable": False},
        {"id": 4, "name": "label", "type": "string", "nullable": True},
        {"id": 5, "name": "embedding", "type": {"list": {"element": "float32"}}, "nullable": False},
    ]}, files


def prepare(args):
    out = args.output.resolve()
    if out.exists():
        raise ValueError(f"output directory already exists: {out}; choose a new directory")
    provenance = {"dataset": args.dataset, "seed": 20261105}
    official = None
    if args.dataset == "synthetic":
        rng = np.random.default_rng(20261105)
        base = rng.integers(-16, 17, size=(args.limit or 2048, 17)).astype(np.float32)
        base[0] = 0
        if len(base) > 2:
            base[2] = base[1]  # exact duplicate across query results
        queries = rng.integers(-16, 17, size=(args.queries, 17)).astype(np.float32)
        queries[0] = 0  # all cosine/IP scores tie, including zero-norm rows
        if args.queries > 1 and len(base) > 1:
            queries[1] = base[1]
        metrics = args.metrics or ["l2", "cosine", "ip"]
        provenance["published_ground_truth"] = "not applicable: synthetic"
    else:
        path = args.input or download(args.dataset, args.cache)
        with h5py.File(path) as source:
            original_size = len(source["train"])
            base = np.asarray(source["train"][:args.limit], dtype=np.float32)
            queries = np.asarray(source["test"][:args.queries], dtype=np.float32)
            if len(base) == original_size:
                official = (np.asarray(source["neighbors"][:len(queries)]),
                            np.asarray(source["distances"][:len(queries)], dtype=np.float64))
        metrics = args.metrics or [DATASETS[args.dataset]]
        provenance.update({"input_sha256": sha256(path), "original_rows": original_size,
                           "source": f"https://ann-benchmarks.com/{args.dataset}.hdf5",
                           "published_ground_truth": "pending" if official is not None else "not used: recomputed for subset"})
    if base.ndim != 2 or queries.ndim != 2 or base.shape[1] != queries.shape[1] or not len(base) or not len(queries):
        raise ValueError("base and queries must be nonempty matrices with equal dimensions")
    if not np.isfinite(base).all() or not np.isfinite(queries).all():
        raise ValueError("this evaluation expects finite input vectors")
    out.mkdir(parents=True)
    np.save(out / "base.npy", base, allow_pickle=False)
    schema, files = write_parquet(base, out / "data", args.file_rows, args.row_group_rows)
    cases, references = [], {}
    all_filters = filters(np.arange(len(base)), len(base))
    published_checked = 0
    for qi, query in enumerate(queries):
        for metric in metrics:
            values = scores(base, query, metric)
            if official is not None and metric == DATASETS[args.dataset]:
                ids, distances = official[0][qi], official[1][qi]
                native = distances ** 2 if metric == "l2" else 1 - distances
                best = nearest(values, all_filters["all"][1], metric, len(ids))
                if (np.any(ids < 0) or np.any(ids >= len(base)) or len(np.unique(ids)) != len(ids)
                        or not np.allclose(values[ids], native, rtol=RTOL, atol=ATOL)
                        or not np.allclose(values[ids], values[best], rtol=RTOL, atol=ATOL)):
                    raise ValueError(f"published ground truth disagrees with f64 oracle for query {qi}")
                published_checked += 1
            for filter_name, (predicate, mask) in all_filters.items():
                if filter_name != "all" and qi >= args.filtered_queries:
                    continue
                ks = args.top_k if filter_name == "all" else [max(args.top_k)]
                best = nearest(values, mask, metric, max(ks))
                for k in ks:
                    name = f"q{qi:05}/{metric}/{filter_name}/k{k}"
                    cases.append({"name": name, "metric": metric, "filter_case": filter_name,
                                  "strict_ties": bool(not query.any()),
                                  "query": {"vector": query.tolist(), "top_k": k,
                                            "filter": predicate, "columns": PROJECTION}})
                    chosen = best[:k]
                    references[name] = {"ids": chosen.tolist(), "scores": values[chosen].tolist(),
                                        "eligible_count": int(np.count_nonzero(mask))}
        print(f"Oracle {qi + 1}/{len(queries)} ({len(base):,} rows)", flush=True)
    if official is not None:
        provenance["published_ground_truth"] = {"queries_checked": published_checked,
            "status": "passed" if published_checked else "not checked: native metric not selected"}
    suite = {"version": 1, "dimension": base.shape[1], "rows": len(base),
             "query_count": len(queries), "provenance": provenance,
             "layout": {"file_rows": args.file_rows, "row_group_rows": args.row_group_rows},
             "tools": {"numpy": np.__version__, "h5py": h5py.__version__, "pyarrow": pa.__version__},
             "schema": schema, "files": files, "cases": cases}
    write_json(out / "expected.json", references)
    write_json(out / "suite.json", suite)
    print(f"Prepared {len(cases)} cases: {out / 'suite.json'}", flush=True)


def check_case(case, expected, record, base):
    if "error" in record:
        raise ValueError(record["error"])
    if record.get("metric") != case["metric"]:
        raise ValueError("metric mismatch")
    hits = record["hits"]
    if len(hits) != len(expected["ids"]) or record["returned_hits"] != len(hits):
        raise ValueError("wrong returned-hit count")
    ids = np.asarray([int(hit["id"]) for hit in hits], dtype=np.int64)
    if len(np.unique(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= len(base)):
        raise ValueError("duplicate or out-of-range IDs")
    if any(str(identity) != hit["id"] for identity, hit in zip(ids, hits)):
        raise ValueError("noncanonical ID")
    if not filters(ids, len(base))[case["filter_case"]][1].all():
        raise ValueError("hit violates filter")
    columns = scalar_columns(ids)
    for index, hit in enumerate(hits):
        wanted = {"ordinal": int(ids[index]), "tenant_id": int(columns["tenant_id"][index]),
                  "label": columns["label"][index]}
        if hit["fields"] != wanted:
            raise ValueError(f"projection mismatch at ID {hit['id']}")
    actual = scores(base[ids], case["query"]["vector"], case["metric"])
    reported = np.asarray([hit["score"] for hit in hits], dtype=np.float64)
    wanted = np.asarray(expected["scores"])
    if not np.isfinite(reported).all() or not np.allclose(reported, actual, rtol=RTOL, atol=ATOL):
        raise ValueError("reported score differs from independently scored returned vector")
    differences = np.diff(reported)
    if np.any(differences < 0 if case["metric"] == "l2" else differences > 0):
        raise ValueError("reported scores are not ordered by the metric")
    if not np.allclose(actual, wanted, rtol=RTOL, atol=ATOL):
        raise ValueError("missing better neighbors or incorrect ranking")
    if case["strict_ties"] and ids.tolist() != expected["ids"]:
        raise ValueError("zero-query deterministic tie order differs")
    counters = record["counters"]
    if counters["rows_selected"] != expected["eligible_count"]:
        raise ValueError("selected-row count differs from independent filter mask")
    # Ordinal < 0 must be eliminated by file statistics before any data scan.
    if case["filter_case"] == "none" and counters["files_scanned"] != 0:
        raise ValueError("impossible ordinal predicate did not prune all files")
    exact = len(set(ids.tolist()) & set(expected["ids"]))
    return {"exact_id_matches": exact, "expected_hits": len(ids),
            "numerical_ranking_difference": not np.allclose(actual, wanted, rtol=1e-12, atol=1e-12),
            "max_score_absolute_error": float(np.max(np.abs(reported - actual))) if len(ids) else 0.0}


def check(args):
    suite = json.loads(args.suite.read_text())
    root = args.suite.parent
    expected = json.loads((root / "expected.json").read_text())
    base = np.load(root / "base.npy", mmap_mode="r", allow_pickle=False)
    cases = {case["name"]: case for case in suite["cases"]}
    records, failures, details = {}, [], []
    for line in args.results.read_text().splitlines():
        record = json.loads(line)
        name = record["name"]
        if name in records or name not in cases:
            failures.append({"name": name, "error": "duplicate or unknown result"})
        records[name] = record
    for name, case in cases.items():
        try:
            detail = check_case(case, expected[name], records[name], base)
            details.append({"name": name, **detail})
        except (ValueError, KeyError, TypeError, OverflowError, IndexError) as error:
            failures.append({"name": name, "error": str(error)})
    total_hits = sum(len(expected[name]["ids"]) for name in cases)
    exact_matches = sum(
        len({str(identity) for identity in expected[name]["ids"]}
            & {hit.get("id") for hit in records.get(name, {}).get("hits", []) if isinstance(hit, dict) and isinstance(hit.get("id"), str)})
        for name in cases
    )
    report = {"dataset": suite["provenance"], "rows": suite["rows"], "queries": suite["query_count"],
              "cases": len(cases), "passed": len(details), "failed": len(failures),
              "exact_id_recall": exact_matches / total_hits if total_hits else 1.0,
              "numerical_ranking_cases": sum(item["numerical_ranking_difference"] for item in details),
              "max_score_absolute_error": max((item["max_score_absolute_error"] for item in details), default=0.0),
              "tolerance": {"rtol": RTOL, "atol": ATOL}, "failures": failures, "details": details}
    write_json(args.report, report)
    print(json.dumps({key: value for key, value in report.items() if key != "details"}, indent=2))
    print(f"Report: {args.report}")
    return 1 if failures else 0


def positive(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="write Parquet, queries and independent expected results")
    prep.add_argument("--dataset", choices=["synthetic", *DATASETS], required=True)
    prep.add_argument("--input", type=Path, help="existing ANN-Benchmarks HDF5; otherwise download/cache")
    prep.add_argument("--cache", type=Path, default=ROOT / "target/search-eval/downloads")
    prep.add_argument("--output", type=Path, required=True, help="new fixture directory")
    prep.add_argument("--queries", type=positive, default=10)
    prep.add_argument("--filtered-queries", type=int, default=3)
    prep.add_argument("--top-k", type=positive, nargs="+", default=[1, 10, 100])
    prep.add_argument("--metrics", choices=["l2", "cosine", "ip"], nargs="+")
    prep.add_argument("--limit", type=positive, help="optional base prefix; recomputes ground truth")
    prep.add_argument("--file-rows", type=positive, default=100000)
    prep.add_argument("--row-group-rows", type=positive, default=8192)
    for name in ["check", "run"]:
        command = commands.add_parser(name, help="check saved results" if name == "check" else "execute Rust runner and check")
        command.add_argument("--suite", type=Path, required=True)
        command.add_argument("--results", type=Path, required=True, help="new output for run, existing JSONL for check")
        command.add_argument("--report", type=Path, required=True, help="new JSON report")
        if name == "run":
            command.add_argument("--runner", type=Path, default=ROOT / "target/release/examples/evaluate_search")
            command.add_argument("--max-file-tasks", type=positive, default=8)
            command.add_argument("--morsel-rows", type=positive, default=8192)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.filtered_queries < 0:
            parser.error("--filtered-queries must be nonnegative")
        args.top_k = sorted(set(args.top_k))
        if args.metrics:
            args.metrics = list(dict.fromkeys(args.metrics))
        prepare(args)
        return 0
    if args.report.exists():
        parser.error("report already exists; choose a new path")
    if args.command == "run":
        if args.results.exists():
            parser.error("results already exist; choose a new path")
        result = subprocess.run([str(args.runner.resolve()), "--suite", str(args.suite.resolve()),
                                 "--output", str(args.results.resolve()),
                                 "--max-file-tasks", str(args.max_file_tasks),
                                 "--morsel-rows", str(args.morsel_rows)], check=False)
        if not args.results.exists():
            return result.returncode or 1
        return max(check(args), int(result.returncode != 0))
    return check(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
