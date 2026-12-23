import unittest

import pandas as pd

from market_risk.data import SECTORS, parse_value_weighted


def sample_text(first="1", second="-2", duplicated=False):
    header = "," + ",".join(SECTORS)
    first_row = "20000103," + ",".join([first] * 10)
    second_row = ("20000103" if duplicated else "20000104") + "," + ",".join([second] * 10)
    equal_row = "20000103," + ",".join(["99"] * 10)
    return "\n".join(["metadata", "Average Value Weighted Returns -- Daily", header, first_row, second_row, "", "Average Equal Weighted Returns -- Daily", header, equal_row, ""])


class TestData(unittest.TestCase):
    def test_selects_value_weighted_and_converts_percentage(self):
        frame = parse_value_weighted(sample_text())
        self.assertEqual(frame.shape, (2, 10))
        self.assertEqual(tuple(frame.columns), SECTORS)
        self.assertEqual(frame.index[0], pd.Timestamp("2000-01-03"))
        self.assertAlmostEqual(frame.iloc[0, 0], 0.01)
        self.assertAlmostEqual(frame.iloc[1, 0], -0.02)

    def test_inclusive_date_filter(self):
        frame = parse_value_weighted(sample_text(), start="2000-01-04", end="2000-01-04")
        self.assertEqual(frame.shape, (1, 10))

    def test_missing_codes_and_inf_are_rejected(self):
        for value in ("-99.99", "-999", "nan", "inf", "-101", ""):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_value_weighted(sample_text(first=value))

    def test_duplicate_dates_are_rejected(self):
        with self.assertRaises(ValueError):
            parse_value_weighted(sample_text(duplicated=True))


if __name__ == "__main__":
    unittest.main()
