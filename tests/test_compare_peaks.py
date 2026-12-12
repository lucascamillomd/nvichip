"""Regression checks for coverage and interval overlap in benchmark reports."""

import gzip
from pathlib import Path
import tempfile
import unittest

from compare_peaks import interval_jaccard_and_overlap, load_peaks, load_summits, peak_summary, summit_concordance


class PeakComparisonTest(unittest.TestCase):
    def test_overlaps_and_duplicates(self):
        candidate = [("a", 5, 15), ("a", 0, 10), ("a", 0, 10), ("b", 0, 3)]
        reference = [("a", 0, 10), ("a", 15, 20), ("c", 1, 3)]
        result = interval_jaccard_and_overlap(candidate, reference)
        self.assertEqual(result["exact_intervals"], 1)
        self.assertEqual(result["intersection_bp"], 10)
        self.assertEqual(result["union_bp"], 25)
        self.assertEqual(result["bp_jaccard"], 0.4)
        self.assertEqual(result["peak_precision_vs_ref"], 0.75)
        self.assertEqual(result["peak_recall_vs_ref"], 0.3333)

    def test_empty_files(self):
        empty = interval_jaccard_and_overlap([], [])
        self.assertIsNone(empty["bp_jaccard"])
        self.assertIsNone(empty["peak_precision_vs_ref"])
        self.assertIsNone(empty["peak_recall_vs_ref"])
        self.assertEqual(peak_summary(empty).count("n/a"), 3)
        candidate_only = interval_jaccard_and_overlap([("a", 0, 3)], [])
        self.assertEqual(candidate_only["bp_jaccard"], 0)
        self.assertEqual(candidate_only["peak_precision_vs_ref"], 0)
        self.assertIsNone(candidate_only["peak_recall_vs_ref"])
        reference_only = interval_jaccard_and_overlap([], [("a", 0, 3)])
        self.assertIsNone(reference_only["peak_precision_vs_ref"])
        self.assertEqual(reference_only["peak_recall_vs_ref"], 0)

    def test_boundaries_by_contig_and_side(self):
        candidate = [("a", 3, 10), ("a", 3, 10), ("a", 20, 27), ("b", 4, 9)]
        reference = [("a", 3, 11), ("a", 19, 27), ("a", 4, 9), ("a", 10, 17)]
        result = interval_jaccard_and_overlap(candidate, reference)
        self.assertEqual(result["exact_intervals"], 0)
        self.assertEqual(result["exact_starts"], 1)
        self.assertEqual(result["exact_ends"], 1)

    def test_gzip_and_invalid_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calls.broadPeak.gz"
            with gzip.open(path, "wt") as out:
                out.write("track name=peaks\n# comment\na\t4\t8\tname\n")
            self.assertEqual(load_peaks(path), [("a", 4, 8)])
            with gzip.open(path, "at") as out:
                out.write("a\t10\t9\n")
            with self.assertRaisesRegex(ValueError, r":4: invalid BED interval"):
                load_peaks(path)

    def test_summit_matches_are_one_to_one(self):
        a = [("a", 101), ("a", 101), ("b", 80), ("a", 300)]
        b = [("a", 51), ("a", 101), ("c", 80), ("a", 249)]
        result = summit_concordance(a, b)
        self.assertEqual(result["exact_summits"], 1)
        self.assertEqual(result["top_summits_within_50bp"], 2)
        self.assertEqual(summit_concordance(a, b, 1)["top_exact_summits"], 0)
        self.assertEqual(summit_concordance(a, b[1:])["top_summits_within_50bp"], 1)
        self.assertEqual(summit_concordance([], b)["top_gpu"], 0)
        with self.assertRaises(ValueError):
            summit_concordance(a, b, 0)

    def test_narrowpeak_summit_ranking(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calls.narrowPeak.gz"
            with gzip.open(path, "wt") as out:
                for score, offset in [(3, 4), (8, 6), (8, 0), (10, -1)]:
                    out.write(f"a\t10\t17\tname\t0\t.\t1\t{score}\t2\t{offset}\n")
            self.assertEqual(load_summits(path), [("a", 16), ("a", 10), ("a", 14)])
            for score, offset in [(2, 7), (2, -2), ("nan", 0), (-1, 4)]:
                with gzip.open(path, "wt") as out:
                    out.write(f"a\t10\t17\tname\t0\t.\t1\t{score}\t2\t{offset}\n")
                with self.assertRaisesRegex(ValueError, r":1: invalid narrowPeak"):
                    load_summits(path)


if __name__ == "__main__":
    unittest.main()
