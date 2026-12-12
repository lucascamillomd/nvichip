"""Regression checks for coverage and interval overlap in benchmark reports."""

import gzip
from pathlib import Path
import tempfile
import unittest

from compare_peaks import interval_jaccard_and_overlap, load_peaks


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
        self.assertEqual(interval_jaccard_and_overlap([], [])["bp_jaccard"], 1)
        self.assertEqual(interval_jaccard_and_overlap([("a", 0, 3)], [])["bp_jaccard"], 0)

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


if __name__ == "__main__":
    unittest.main()
