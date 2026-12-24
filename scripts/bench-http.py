#!/usr/bin/env python3
"""Concurrent HTTP benchmark driver for a running `tarn serve` instance."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import math
from pathlib import Path
import queue
import sys
import time
import urllib.parse


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(p * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def build_payloads(queries, top_k, mode, nprobe, candidate_limit, filt, columns):
    payloads = []
    for item in queries:
        body = {
            "vector": item["vector"],
            "top_k": top_k,
            "mode": mode,
        }
        if mode == "auto" and (nprobe is not None or candidate_limit is not None):
            ann = {}
            if nprobe is not None:
                ann["nprobe"] = nprobe
            if candidate_limit is not None:
                ann["candidate_limit"] = candidate_limit
            body["ann"] = ann
        if filt is not None:
            body["filter"] = filt
        if columns:
            body["columns"] = columns
        payloads.append(json.dumps(body, separators=(",", ":")).encode("utf-8"))
    return payloads


def post_one(conn, path, payload):
    started = time.perf_counter()
    conn.request(
        "POST",
        path,
        body=payload,
        headers={"Content-Type": "application/json", "Connection": "keep-alive"},
    )
    resp = conn.getresponse()
    raw = resp.read()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {raw.decode('utf-8', 'replace')}")
    return elapsed_ms, json.loads(raw)


def main():
    parser = argparse.ArgumentParser(description="Benchmark `tarn serve` over HTTP")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--mount", required=True, help="Mount path, e.g. /bench/sift1m")
    parser.add_argument("--queries", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--mode", choices=["auto", "exact"], default="auto")
    parser.add_argument("--nprobe", type=int, default=None)
    parser.add_argument("--candidate-limit", type=int, default=None)
    parser.add_argument("--filter-json", default=None)
    parser.add_argument("--columns", default="")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--require-execution", choices=["ann", "scan"], default=None)
    args = parser.parse_args()

    parsed = urllib.parse.urlparse(args.url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    mount = args.mount.lstrip("/")
    path = f"/v1/search/{mount}"
    filt = json.loads(args.filter_json) if args.filter_json else None
    columns = [c for c in args.columns.split(",") if c]

    all_queries = json.loads(args.queries.read_text())
    queries = all_queries[: args.limit]
    payloads = build_payloads(
        queries, args.top_k, args.mode, args.nprobe, args.candidate_limit, filt, columns
    )

    # Serial warmup on a single persistent connection.
    warm_conn = http.client.HTTPConnection(host, port, timeout=120)
    for i in range(args.warmup):
        _, resp = post_one(warm_conn, path, payloads[i % len(payloads)])
        if args.require_execution and resp.get("execution") != args.require_execution:
            raise RuntimeError(
                f"warmup expected execution={args.require_execution}, got {resp.get('execution')} "
                f"({resp.get('plan_reason')})"
            )
    warm_conn.close()

    work = queue.Queue()
    for idx in range(len(queries)):
        work.put(idx)

    results = []

    def worker():
        conn = http.client.HTTPConnection(host, port, timeout=120)
        local = []
        try:
            while True:
                try:
                    idx = work.get_nowait()
                except queue.Empty:
                    break
                client_ms, resp = post_one(conn, path, payloads[idx])
                if args.require_execution and resp.get("execution") != args.require_execution:
                    raise RuntimeError(
                        f"query {idx}: expected execution={args.require_execution}, "
                        f"got {resp.get('execution')} ({resp.get('plan_reason')})"
                    )
                neighbors = queries[idx].get("neighbors", [])
                recall = None
                if neighbors and filt is None:
                    truth = set(neighbors[: args.top_k])
                    returned = {hit["id"] for hit in resp.get("hits", [])}
                    recall = len(truth & returned) / args.top_k
                local.append(
                    {
                        "query": idx,
                        "client_ms": client_ms,
                        "took_ms": resp.get("took_ms"),
                        "execution": resp.get("execution"),
                        "returned_hits": resp.get("returned_hits"),
                        "recall": recall,
                        "io": resp.get("io"),
                        "index_io": resp.get("index_io"),
                        "counters": resp.get("counters"),
                        "ann": resp.get("ann"),
                    }
                )
        finally:
            conn.close()
        return local

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [pool.submit(worker) for _ in range(args.concurrency)]
        for fut in futs:
            results.extend(fut.result())
    batch_secs = time.perf_counter() - started
    results.sort(key=lambda r: r["query"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        for row in results:
            out.write(json.dumps(row) + "\n")

    client_ms = [r["client_ms"] for r in results]
    took_ms = [float(r["took_ms"]) for r in results]
    recalls = [r["recall"] for r in results if r["recall"] is not None]
    src_gets = [r["io"]["object_gets"] + r["io"]["range_gets"] for r in results]
    src_bytes = [r["io"]["bytes_read"] for r in results]
    idx_gets = [r["index_io"]["object_gets"] + r["index_io"]["range_gets"] for r in results]
    idx_bytes = [r["index_io"]["bytes_read"] for r in results]

    summary = {
        "mount": args.mount,
        "mode": args.mode,
        "execution": results[0]["execution"] if results else None,
        "nprobe": args.nprobe,
        "candidate_limit": args.candidate_limit,
        "concurrency": args.concurrency,
        "queries": len(results),
        "batch_secs": round(batch_secs, 4),
        "qps": round(len(results) / batch_secs, 2),
        "recall_mean": round(sum(recalls) / len(recalls), 6) if recalls else None,
        "client_p50_ms": round(percentile(client_ms, 0.50), 3),
        "client_p95_ms": round(percentile(client_ms, 0.95), 3),
        "client_p99_ms": round(percentile(client_ms, 0.99), 3),
        "client_mean_ms": round(sum(client_ms) / len(client_ms), 3),
        "server_p50_ms": round(percentile(took_ms, 0.50), 3),
        "server_p95_ms": round(percentile(took_ms, 0.95), 3),
        "server_p99_ms": round(percentile(took_ms, 0.99), 3),
        "source_gets_mean": round(sum(src_gets) / len(src_gets), 2),
        "source_bytes_mean": round(sum(src_bytes) / len(src_bytes), 1),
        "index_gets_mean": round(sum(idx_gets) / len(idx_gets), 2),
        "index_bytes_mean": round(sum(idx_bytes) / len(idx_bytes), 1),
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
