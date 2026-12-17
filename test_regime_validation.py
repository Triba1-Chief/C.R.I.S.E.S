"""Synthetic checks for the monthly benchmark. No workbook required."""
import unittest

import numpy as np
import pandas as pd

from src.validate_regimes import MARKET, features, fold, pairs


class MonthlyValidation(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.raw = pd.DataFrame({
            "country": ["A"] * 72 + ["B"] * 72,
            "date": list(pd.date_range("2010-01-01", periods=72, freq="MS")) * 2,
            MARKET[0]: rng.normal(size=144),
            MARKET[1]: rng.normal(size=144),
        })

    def test_missing_month_restarts_window(self):
        self.raw.loc[12, MARKET[1]] = np.nan
        panel = features(self.raw)
        months = panel.loc[panel.country == "A", "month"]
        self.assertEqual(str(months.iloc[0]), "2010-12")
        self.assertEqual(str(months.iloc[1]), "2012-01")
        self.assertEqual(len(pairs(panel)), len(panel) - 3)

    def test_no_cross_country_pairs(self):
        panel = features(self.raw)
        panel.loc[panel.country == "B", MARKET] = 100
        joined = pairs(panel)
        self.assertTrue((joined[MARKET[0] + "_next"] == 100).equals(joined.country == "B"))

    def test_duplicate_month_is_ambiguous(self):
        with self.assertRaises(ValueError):
            features(pd.concat([self.raw, self.raw.iloc[:1]]))

    def test_undated_and_constant_values(self):
        self.raw.loc[0, "date"] = pd.NaT
        self.raw.loc[self.raw.country == "B", MARKET[0]] = 0
        panel = features(self.raw)
        self.assertEqual(len(panel), 60)
        self.assertEqual(set(panel.country), {"A"})

    def test_future_changes_leave_prior_fold_unchanged(self):
        expected = fold(features(self.raw), 2014)
        self.assertEqual(expected["train"], 72)
        self.assertEqual(expected["n"], 24)
        self.raw.loc[self.raw.date.dt.year == 2015, MARKET] = 1000
        self.assertEqual(fold(features(self.raw.sample(frac=1, random_state=3)), 2014),
                         expected)


if __name__ == "__main__":
    unittest.main()
