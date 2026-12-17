"""Run from the repository root after training."""
import csv
import math
import unittest
from pathlib import Path


class DashboardContract(unittest.TestCase):
    def test_scores_and_bands(self):
        with Path("data/gmm_predictions_dashboard.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(rows)
        for row in rows:
            score = float(row["crisis_prob"])
            self.assertTrue(math.isfinite(score) and 0 <= score <= 1)
            expected = "GREEN" if score < .2 else "YELLOW" if score < .5 else "RED"
            self.assertEqual(expected, row["risk_level"])
        self.assertTrue(any(r["date"] and r["country"] for r in rows))


if __name__ == "__main__":
    unittest.main()
