"""Regression tests for the independent search oracle and result checker.

Run with: target/search-eval-venv/bin/python -m unittest discover -s scripts \
    -p test_search_eval.py
"""

from argparse import Namespace
from contextlib import redirect_stdout
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import pyarrow.parquet as pq


SPEC = importlib.util.spec_from_file_location(
    "search_eval", Path(__file__).with_name("search-eval.py")
)
EVAL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVAL)


def hit(identity, score):
    """Spell out the fixture metadata separately from the production helper."""
    return {
        "id": str(identity),
        "score": score,
        "fields": {
            "ordinal": identity,
            "tenant_id": identity % 10,
            "label": None if identity % 7 == 0 else (
                "alpha" if identity % 3 == 0 else "beta"
            ),
        },
    }


def record(hits, metric="l2", selected=5, files_scanned=1):
    return {
        "name": "example",
        "metric": metric,
        "hits": hits,
        "returned_hits": len(hits),
        "counters": {"rows_selected": selected, "files_scanned": files_scanned},
    }


class OracleTests(unittest.TestCase):
    def test_native_metric_values_and_zero_norm_cosine(self):
        base = np.array([[0, 0], [1, 0], [0, 2], [-2, 0]], dtype=np.float32)
        query = [2, 0]
        np.testing.assert_array_equal(EVAL.scores(base, query, "l2"), [4, 1, 8, 16])
        np.testing.assert_array_equal(EVAL.scores(base, query, "ip"), [0, 2, 0, -4])
        np.testing.assert_array_equal(EVAL.scores(base, query, "cosine"), [0, 1, 0, -1])
        np.testing.assert_array_equal(EVAL.scores(base, [0, 0], "cosine"), [0] * 4)

    def test_l2_near_duplicates_keep_small_distance(self):
        base = np.array([[100000, 100001], [100000, 100000]], dtype=np.float32)
        np.testing.assert_array_equal(EVAL.scores(base, [100000, 100000], "l2"), [1, 0])

    def test_sql_not_keeps_unknown_out(self):
        masks = EVAL.filters(np.arange(15), 15)
        np.testing.assert_array_equal(
            np.flatnonzero(masks["not"][1]), [1, 2, 4, 5, 8, 10, 11, 13]
        )
        np.testing.assert_array_equal(np.flatnonzero(masks["null"][1]), [0, 7, 14])
        # UNKNOWN OR TRUE is TRUE: null-labelled ordinal 0 still qualifies.
        np.testing.assert_array_equal(np.flatnonzero(masks["or"][1]), [0, 1, 2, 3, 6, 9, 12])

    def test_filtered_top_k_is_recomputed_from_all_eligible_rows(self):
        base = np.arange(20, dtype=np.float32).reshape(-1, 1)
        values = EVAL.scores(base, [0], "l2")
        masks = EVAL.filters(np.arange(20), 20)
        np.testing.assert_array_equal(EVAL.nearest(values, masks["all"][1], "l2", 2), [0, 1])
        np.testing.assert_array_equal(EVAL.nearest(values, masks["tenant"][1], "l2", 2), [3, 13])

    def test_nearest_breaks_boundary_ties_by_ordinal(self):
        values = np.array([2, 1, 1, 0, 1], dtype=np.float64)
        mask = np.ones(5, dtype=bool)
        np.testing.assert_array_equal(EVAL.nearest(values, mask, "l2", 3), [3, 1, 2])
        np.testing.assert_array_equal(EVAL.nearest(values, mask, "ip", 3), [0, 1, 2])
        np.testing.assert_array_equal(EVAL.nearest(values, ~mask, "l2", 3), [])


class CheckerTests(unittest.TestCase):
    def setUp(self):
        self.base = np.arange(5, dtype=np.float32).reshape(-1, 1)
        self.case = {
            "name": "example", "metric": "l2", "filter_case": "all", "strict_ties": False,
            "query": {"vector": [1], "top_k": 2, "filter": None, "columns": EVAL.PROJECTION},
        }
        self.expected = {"ids": [1, 0], "scores": [0, 1], "eligible_count": 5}
        self.record = record([hit(1, 0), hit(0, 1)])

    def check(self, value=None):
        return EVAL.check_case(self.case, self.expected, value or self.record, self.base)

    def test_correct_results_and_equally_good_boundary_replacement_pass(self):
        self.assertEqual(self.check()["exact_id_matches"], 2)
        alternative = record([hit(1, 0), hit(2, 1)])
        detail = self.check(alternative)
        self.assertEqual(detail["exact_id_matches"], 1)
        self.assertFalse(detail["numerical_ranking_difference"])

    def test_corrupted_results_fail(self):
        corruptions = {
            "duplicate ID": record([hit(1, 0), hit(1, 0)]),
            "out-of-range ID": record([hit(1, 0), hit(50, 1)]),
            "incorrect score": record([hit(1, 0), hit(0, 7)]),
            "nonfinite score": record([hit(1, float("nan")), hit(0, 1)]),
            "missing hit": record([hit(1, 0)]),
            "wrong order": record([hit(0, 1), hit(1, 0)]),
            "worse neighbor": record([hit(1, 0), hit(4, 9)]),
            "selected-row count": record([hit(1, 0), hit(0, 1)], selected=4),
            "wrong metric": record([hit(1, 0), hit(0, 1)], metric="ip"),
            "execution error": {"error": "scan failed"},
        }
        wrong_projection = copy.deepcopy(self.record)
        wrong_projection["hits"][0]["fields"]["label"] = "alpha"
        corruptions["wrong projection"] = wrong_projection
        noncanonical = copy.deepcopy(self.record)
        noncanonical["hits"][0]["id"] = "01"
        corruptions["noncanonical ID"] = noncanonical
        wrong_count = copy.deepcopy(self.record)
        wrong_count["returned_hits"] = 5
        corruptions["wrong reported count"] = wrong_count
        for name, value in corruptions.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.check(value)

    def test_filter_violation_fails_even_when_vector_is_nearer(self):
        self.base = np.arange(20, dtype=np.float32).reshape(-1, 1)
        self.case["filter_case"] = "tenant"
        self.case["query"].update({"vector": [0], "filter": {
            "field": "tenant_id", "op": "eq", "value": 3,
        }})
        self.expected = {"ids": [3, 13], "scores": [9, 169], "eligible_count": 2}
        with self.assertRaisesRegex(ValueError, "filter"):
            self.check(record([hit(0, 0), hit(1, 1)], selected=2))

    def test_zero_query_requires_deterministic_tie_order(self):
        self.case.update({"metric": "ip", "strict_ties": True})
        self.case["query"]["vector"] = [0]
        self.expected = {"ids": [0, 1], "scores": [0, 0], "eligible_count": 5}
        self.check(record([hit(0, 0), hit(1, 0)], metric="ip"))
        with self.assertRaisesRegex(ValueError, "tie order"):
            self.check(record([hit(1, 0), hit(0, 0)], metric="ip"))

    def test_reported_scores_must_be_sorted_even_within_numeric_tolerance(self):
        for metric in ["l2", "cosine", "ip"]:
            with self.subTest(metric=metric):
                # Both hits have exact score 1. The individually acceptable
                # f32 errors must not excuse an incorrectly ordered response.
                self.base = np.array([[1], [1]], dtype=np.float32)
                self.case.update({"metric": metric, "strict_ties": False})
                self.case["query"]["vector"] = [0 if metric == "l2" else 1]
                self.expected = {"ids": [0, 1], "scores": [1, 1], "eligible_count": 2}
                reported = [1.000001, 0.999999] if metric == "l2" else [0.999999, 1.000001]
                value = record([hit(0, reported[0]), hit(1, reported[1])], metric=metric, selected=2)
                with self.assertRaises(ValueError):
                    self.check(value)

    def test_empty_result_still_checks_pruning(self):
        self.case["filter_case"] = "none"
        self.expected = {"ids": [], "scores": [], "eligible_count": 0}
        self.check(record([], selected=0, files_scanned=0))
        with self.assertRaisesRegex(ValueError, "prune"):
            self.check(record([], selected=0, files_scanned=1))

    def test_missing_duplicate_and_unknown_case_results_fail_whole_run(self):
        scenarios = {
            "missing": [],
            "duplicate": [self.record, self.record],
            "unknown": [self.record, {**self.record, "name": "unknown"}],
        }
        for name, records in scenarios.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / "suite.json").write_text(json.dumps({
                    "cases": [self.case], "provenance": {}, "rows": 5, "query_count": 1,
                }))
                (root / "expected.json").write_text(json.dumps({"example": self.expected}))
                np.save(root / "base.npy", self.base)
                (root / "results.jsonl").write_text("".join(json.dumps(item) + "\n" for item in records))
                args = Namespace(suite=root / "suite.json", results=root / "results.jsonl",
                                 report=root / "report.json")
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(EVAL.check(args), 1)
                self.assertGreater(json.loads(args.report.read_text())["failed"], 0)


class PreparationTests(unittest.TestCase):
    def prepare_args(self, root, limit):
        return Namespace(
            dataset="sift-128-euclidean", input=root / "source.hdf5", cache=root / "cache",
            output=root / "prepared", limit=limit, queries=1, metrics=None,
            file_rows=2, row_group_rows=1, top_k=[1, 2], filtered_queries=1,
        )

    def source_file(self, path, corrupt=False):
        with h5py.File(path, "w") as source:
            source["train"] = np.array([[10], [20], [30], [0]], dtype=np.float32)
            source["test"] = np.array([[0]], dtype=np.float32)
            source["neighbors"] = np.array([[99, 98]] if corrupt else [[3, 0]], dtype=np.int64)
            source["distances"] = np.array([[0, 10]], dtype=np.float32)

    def test_subset_recomputes_ground_truth_and_does_not_read_published_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = self.prepare_args(root, limit=3)
            # Deliberately invalid official IDs expose accidental full-GT reuse.
            self.source_file(args.input, corrupt=True)
            with redirect_stdout(io.StringIO()):
                EVAL.prepare(args)
            suite = json.loads((args.output / "suite.json").read_text())
            expected = json.loads((args.output / "expected.json").read_text())
            self.assertEqual(suite["provenance"]["published_ground_truth"], "not used: recomputed for subset")
            self.assertEqual(expected["q00000/l2/all/k2"]["ids"], [0, 1])
            self.assertEqual(expected["q00000/l2/all/k2"]["scores"], [100, 400])
            first = pq.ParquetFile(args.output / "data/part-00000.parquet")
            self.assertEqual(first.metadata.num_row_groups, 2)
            self.assertEqual(first.schema.column(4).path, "embedding.list.element")
            self.assertEqual(first.schema_arrow.field("embedding").metadata[b"PARQUET:field_id"], b"5")
            self.assertEqual(suite["files"][0]["statistics"]["upper_bounds"]["2"], 1)

    def test_full_dataset_verifies_published_native_distance_conversion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = self.prepare_args(root, limit=None)
            self.source_file(args.input)
            with redirect_stdout(io.StringIO()):
                EVAL.prepare(args)
            suite = json.loads((args.output / "suite.json").read_text())
            expected = json.loads((args.output / "expected.json").read_text())
            self.assertEqual(suite["provenance"]["published_ground_truth"], {
                "queries_checked": 1, "status": "passed",
            })
            self.assertEqual(expected["q00000/l2/all/k2"]["ids"], [3, 0])
            self.assertEqual(expected["q00000/l2/all/k2"]["scores"], [0, 100])

    def test_full_dataset_rejects_corrupt_published_ground_truth(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = self.prepare_args(root, limit=None)
            self.source_file(args.input, corrupt=True)
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "published ground truth"):
                EVAL.prepare(args)


if __name__ == "__main__":
    unittest.main()
