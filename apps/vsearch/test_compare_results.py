import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from compare_results import compare


HEADER = "vsearch-results-v1\t1\t2\t1\t2\t4\t4\n"
CANDIDATES = "9007199254740993,42,42,-1"
TOP = "42,42,9007199254740993,-1"
DISTANCES = "3f800000,7fc00001,ff800000,7f800000"


def row(batch, query, phase, candidates=CANDIDATES, top=TOP, distances=DISTANCES,
        missing_candidate="3", missing_result="3", recall="0.25\t0.5"):
    return f"{batch}\t{query}\t{query}\t{phase}\t{candidates}\t{top}\t{distances}\t{missing_candidate}\t{missing_result}\t{recall}\n"


ROWS = [row(0, 0, "W"), row(1, 1, "M"), row(2, 0, "M")]
FIXTURE = HEADER + "".join(ROWS) + "end\n"


class CompareResultsTest(unittest.TestCase):
    def run_compare(self, other, expected_status, message, **options):
        result = io.StringIO()
        with contextlib.redirect_stdout(result):
            self.assertEqual(compare(io.StringIO(FIXTURE), io.StringIO(other), **options), expected_status)
        self.assertIn(message, result.getvalue())
        return result.getvalue()

    def test_exact_including_duplicates_missing_and_nonfinite_words(self):
        output = self.run_compare(FIXTURE, 0, "PASS")
        self.assertIn("Compared batches: 3, queries: 3", output)
        self.assertIn("[0.25, 0.5] over 2 queries", output)

    def test_candidate_order_and_top_order(self):
        for old, new, category in [
            (CANDIDATES, "42,9007199254740993,42,-1", "candidate_id"),
            (TOP, "42,9007199254740993,42,-1", "top_id"),
        ]:
            with self.subTest(category=category):
                output = self.run_compare(FIXTURE.replace(old, new, 1), 1, category + "=2")
                self.assertIn(f"First mismatch: {category} batch=0 query=0 position=", output)

    def test_missing_positions(self):
        changed = row(0, 0, "W", top="42,-1,9007199254740993,42", missing_result="1")
        self.run_compare(FIXTURE.replace(ROWS[0], changed), 1, "missing_result=2")
        changed = row(0, 0, "W", candidates="-1,42,42,1", missing_candidate="0")
        self.run_compare(FIXTURE.replace(ROWS[0], changed), 1, "missing_candidate=2")
        changed = row(0, 0, "W", missing_result="2")
        self.run_compare(FIXTURE.replace(ROWS[0], changed), 1, "malformed=1")

    def test_distance_tolerances_and_nonfinite_payloads(self):
        changed = FIXTURE.replace("3f800000", "3f800001", 1)
        output = self.run_compare(changed, 1, "distance=1")
        self.assertIn("Maximum finite distance error: 1.1920928955078125e-07", output)
        self.run_compare(changed, 0, "PASS", atol=2e-7)
        self.run_compare(changed, 0, "PASS", rtol=2e-7)
        self.run_compare(changed, 1, "distance=1", rtol=1e-8)
        for old, new in [("7fc00001", "7fc00002"), ("ff800000", "7f800000"), ("7f800000", "3f800000")]:
            with self.subTest(old=old, new=new):
                self.run_compare(FIXTURE.replace(old, new, 1), 1, "distance=1", atol=10)

    def test_signed_zero(self):
        left = FIXTURE.replace("3f800000", "00000000", 1)
        right = FIXTURE.replace("3f800000", "80000000", 1)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(compare(io.StringIO(left), io.StringIO(right)), 1)
            self.assertEqual(compare(io.StringIO(left), io.StringIO(right), atol=0), 0)

    def test_order_and_duplicate_records(self):
        self.run_compare(HEADER + ROWS[1] + ROWS[0] + ROWS[2] + "end\n", 1, "query_order=2")
        self.run_compare(FIXTURE.replace(ROWS[1], ROWS[0]), 1, "query_order=1")
        self.run_compare(FIXTURE.replace("end\n", ROWS[2] + "end\n"), 1, "invalid_end=1")

    def test_bad_input(self):
        self.run_compare(FIXTURE.replace(ROWS[2], ""), 1, "missing_records=1")
        self.run_compare(FIXTURE[:-1], 1, "invalid_end=1")
        self.run_compare(FIXTURE.replace("3f800000", "invalid", 1), 1, "malformed=1")
        self.run_compare("bad\n", 1, "input_error=1")

    def test_counts(self):
        shorter = HEADER.replace("\t1\t2\t1\t2", "\t1\t1\t1\t2", 1) + ROWS[0] + ROWS[1] + "end\n"
        output = self.run_compare(shorter, 1, "batch_count=1")
        self.assertIn("query_count=1", output)
        self.assertIn("unpaired_query=1", output)

    def test_recalls(self):
        changed = row(1, 1, "M", recall="0.5\t0.75")
        output = self.run_compare(FIXTURE.replace(ROWS[1], changed), 1, "aggregate_recall=1")
        self.assertIn("id_recall=1", output)
        self.assertIn("tie_recall=1", output)

    def test_matching_aggregate_does_not_hide_query_differences(self):
        changed = FIXTURE.replace(ROWS[1], row(1, 1, "M", recall="0.5\t0.75"))
        changed = changed.replace(ROWS[2], row(2, 0, "M", recall="0\t0.25"))
        output = self.run_compare(changed, 1, "id_recall=2")
        self.assertNotIn("aggregate_recall=", output)

    def test_cli_exit_status(self):
        script = Path(__file__).with_name("compare_results.py")
        with tempfile.TemporaryDirectory() as root:
            left, right = Path(root) / "left.tsv", Path(root) / "right.tsv"
            left.write_bytes(FIXTURE.encode("ascii"))
            for content, options, status in [(FIXTURE, [], 0), ("bad\n", [], 1), (FIXTURE, ["--atol", "nan"], 2)]:
                with self.subTest(status=status):
                    right.write_bytes(content.encode("ascii"))
                    result = subprocess.run([sys.executable, script, left, right, *options], capture_output=True, text=True)
                    self.assertEqual(result.returncode, status, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
