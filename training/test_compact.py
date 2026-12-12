"""Small offline tests for the model-only training and evaluation pipeline."""
import contextlib
import io
import json
from pathlib import Path
from subprocess import CompletedProcess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import benchmark
import compact
import domains
import fit_compact
import references
import sensitivity
from pack import hash64


class CorpusTests(unittest.TestCase):
    def test_short_phrase_scenarios_keep_queries_and_support_separate(self):
        dev = {doc["note"] for _, (_, _, queries) in sensitivity.phrases("dev")
               for doc, _ in queries}
        groups = list(sensitivity.phrases("test"))
        test = {doc["note"] for _, (_, _, queries) in groups for doc, _ in queries}
        self.assertEqual((len(dev), len(groups), len(test)), (150, 8, 240))
        for _, data in groups:
            folders, refs, queries = data
            self.assertEqual((len(folders), len(queries)), (6, 30))
            self.assertTrue(all(len(group) == 3 for group in refs))
            self.assertFalse(test.intersection(sum(refs, [])))
            self.assertEqual(sensitivity.bare(data)[1:], data[1:])

    def test_examples_and_notebooks_are_disjoint(self):
        books = domains.notebooks()
        samples = [note for book in books for notes in book.values() for note in notes]
        self.assertEqual((len(books), sum(map(len, books)), len(set(samples))), (14, 96, 576))
        self.assertEqual(len(domains.topics()), 64)
        self.assertEqual(len(domains.topics("boundaries.tsv")), 171)
        for _, data in benchmark.field_notes():
            folders, refs, queries = data
            seen = set(sum(refs, []))
            self.assertEqual(len(set(folders)), len(refs))
            self.assertEqual(len(seen), len(refs) * 3)
            self.assertFalse(set(samples) & seen)
            for note, _ in queries:
                self.assertNotIn(note["note"], seen)
                self.assertNotIn(note["note"], samples)

    def test_same_tickets_support_two_folder_schemes(self):
        collections = dict(benchmark.field_notes())
        self.assertEqual(sum(len(qs) for _, _, qs in collections.values()), 128)
        by_place, by_issue = [
            {query["note"]: label for query, label in collections[key][2]} for key in ("places", "issues")
        ]
        self.assertEqual(by_place.keys(), by_issue.keys())
        self.assertEqual(len(set(zip(by_place.values(), (by_issue[q] for q in by_place)))), 16)

    def test_remove_target_keeps_support_aligned(self):
        folders = list("ABCDE")
        refs = [[s + str(i) for i in range(4)] for s in folders]
        data = folders, refs, [({"note": "text"}, 1), ({"note": "unknown"}, None)]
        good, missing, unknown = list(benchmark.requests(data, "mixed"))
        self.assertEqual(good[1:], (1, "present"))
        self.assertEqual(missing[1:], (None, "missing"))
        self.assertEqual(unknown[1:], (None, "unknown"))
        self.assertEqual(missing[0]["folders"], list("ACDE"))
        self.assertEqual(missing[0]["support"], [[], ["C0", "C1"], ["D0", "D1", "D2"], []])

    def test_per_folder_breakdown_keeps_all_competitors(self):
        data = (["x", "y", "z"], [["xx"], ["yy"], []],
                [({"note": "q"}, 1), ({"note": "r"}, None), ({"note": "s"}, 1)])
        groups = dict(benchmark.by_folder(data))
        self.assertEqual(list(groups), ["y"])
        self.assertEqual(groups["y"][:2], data[:2])
        self.assertEqual([x[2] for x in benchmark.requests(groups["y"], "1")],
                         ["present", "missing", "present", "missing"])

    def test_abstention_and_wrong_directory_are_independent(self):
        data = (["x", "y"], [[], []], [({"note": str(i)}, label)
                                      for i, label in enumerate([0, 1, 1, None])])
        with patch.object(benchmark.subprocess, "run") as cli:
            cli.return_value.stdout = "\n".join(map(json.dumps, [0, None, None, 0, 0, None, None]))
            report = benchmark.replay("bin", "dir", benchmark.requests(data, "0"))
        self.assertEqual([report[k] for k in ("correct", "abstain", "wrong", "fp_missing", "fp_unknown")],
                         [1, 1, 1, 1, 0])
        self.assertEqual(report["accuracy"], round(4 / 7, 5))

    def test_ranking_diagnostics_exclude_absent_targets(self):
        data = (["a", "b"], [[], []], [({"note": "x"}, 1), ({"note": "y"}, 0)])
        with tempfile.TemporaryDirectory() as tmp, patch.object(benchmark.subprocess, "run") as cli:
            path = Path(tmp)
            (path / "policy.json").write_text('{"rank": [1, 0, 0]}', encoding="utf-8")
            cli.side_effect = [
                CompletedProcess([], 0, "null\nnull\n0\nnull\n"),
                CompletedProcess([], 0, "[[0,0,0],[1,0,0]]\n[[1,0,0],[0,0,0]]\n"),
            ]
            report = benchmark.replay("bin", path, benchmark.requests(data, "0"), diagnose=True)
            self.assertEqual(cli.call_args.args[0][-1], "metric-features")
            self.assertEqual(len(cli.call_args.kwargs["input"].splitlines()), 2)
            self.assertEqual([report[k] for k in ("top1", "blocked_correct", "correct")], [2, 1, 1])

    def test_short_references_removed_from_queries_before_sampling_shots(self):
        def fake_minds(language, short=False):
            labels = ["a", "b"]
            pool = [[f"{label}{i}" for i in range(7)] for label in labels]
            query = [({"note": text}, i) for i, group in enumerate(pool) for text in group]
            return labels, [["long " + text for text in group] for group in pool], query if short else []

        with patch.object(references, "minds", fake_minds):
            trials = list(references.trials(3))
            self.assertEqual(trials, list(references.trials(3)))
        for pool, _, (_, refs, queries) in trials:
            self.assertEqual(len(queries), 14 if pool == "long" else 8)
            self.assertFalse(set(sum(refs, [])) & {doc["note"] for doc, _ in queries})

    def test_missing_folder_never_leaks_back_through_noisy_references(self):
        data = (list("abc"), [[label] * 3 for label in "abc"], [({"note": "x"}, 1)])
        good, absent = list(sensitivity.noisy(data, "misfiled"))
        self.assertEqual(good[0]["support"][0], ["a", "a", "b"])
        self.assertEqual(absent[0]["support"], [["a", "a", "c"], ["c", "c", "a"]])
        for n in (1, 2, 3):
            positive, negative = list(sensitivity.candidates(data, n, 1))
            self.assertEqual(positive[0]["folders"][positive[1]], "b")
            self.assertNotIn("b", negative[0]["folders"])
            self.assertEqual(len(negative[0]["folders"]), max(1, n - 1))


class EncoderTests(unittest.TestCase):
    def test_prefix_slots_and_row_quantization(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp)
            rows = np.zeros((2, 256), dtype="f")
            rows[:, 0] = [-3., 8.]
            compact.write_lexicon(path, ["归档", "归"], [-1., -2.], rows)
            table = np.fromfile(path / "prefix.bin", "<u8")
            indices = np.fromfile(path / "ids.bin", "<u4")
            lookup = dict(zip(table.tolist(), indices.tolist()))
            self.assertEqual([lookup[0], lookup[hash64("归")], lookup[hash64("归档")]], [0, 2, 1])
            self.assertEqual(len(table) & (len(table) - 1), 0)
            binary = np.fromfile(path / "lex.bin", "i1").reshape(-1, 272)
            self.assertEqual(binary[:, 16].tolist(), [-127, 127])
            with self.assertRaises(ValueError):
                compact.write_lexicon(path, ["归档", "归档"], [-1., -2.], rows)

    def test_calendar_identity_and_hierarchy(self):
        dates = compact.calendar_vectors()
        np.testing.assert_array_equal(dates["第三季度"], dates["▁Q3"])
        self.assertAlmostEqual(float(dates["2028"] @ dates["2029年"]), 0.)
        self.assertGreater(dates["8月"] @ dates["Q3"], dates["八月"] @ dates["Q4"])
        words, scores, rows = compact.merge_dates(["Q1", "文档"], [-12., -9.], np.zeros((2, 256)))
        self.assertEqual((len(words), len(scores)), (len(set(words)), len(rows)))
        self.assertEqual(scores[1], -9.)
        self.assertEqual(words.count("Q1"), 1)

    def test_boundary_forms_preserve_interior_tokens_and_merge_shared_terms(self):
        vectors = np.eye(4, 256, dtype="f")
        with patch.object(compact, "enc", return_value=vectors):
            words, scores, rows = compact.boundary_vectors(
                ["海洋", "▁天气"], [-10., -12.], vectors[:2], .65,
                [["海洋", "风浪", "海岸"], ["天气", "风浪"]],
            )
        self.assertEqual(words.count("▁风浪"), 1)
        self.assertEqual(words.count("▁天气"), 1)
        self.assertEqual(scores, [-10., -6., -6., -6., -6.])
        np.testing.assert_array_equal(rows[0], vectors[0])
        shared = rows[words.index("▁风浪")]
        self.assertGreater(min(shared[0], shared[3]), 0.)
        self.assertAlmostEqual(float(np.linalg.norm(shared)), 10., places=5)

    def test_pairs_and_out_of_scope_calibration(self):
        labels = np.array([1, 2, -1])
        scores = np.array([[.2, .9, .4], [.5, .2, .3], [.1, .3, .2]])
        valid, correct, absent = fit_compact.pairs(labels, scores)
        np.testing.assert_allclose(valid, [[.9, .5], [.5, .2]])
        np.testing.assert_array_equal(correct, [True, False])
        np.testing.assert_allclose(absent, [[.4, .2], [.5, .3], [.3, .1]])
        np.testing.assert_array_equal(scores[0], [.2, .9, .4])


if __name__ == "__main__":
    unittest.main()
