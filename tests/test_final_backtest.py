import unittest

import numpy as np
import pandas as pd

from run_final_backtest import forecast_evaluation_dates


class TestFinalEvaluationDates(unittest.TestCase):
    def setUp(self):
        self.losses = pd.Series(np.arange(16, dtype=float), index=pd.bdate_range("2020-01-01", periods=16))

    def test_exact_test_interval_and_warmup(self):
        result = forecast_evaluation_dates(self.losses, 8, 14, 4, (0.75,))
        self.assertEqual(len(result), 12)
        self.assertEqual(result.date.nunique(), 6)
        date = self.losses.index[8]
        first = result[(result.date == date) & (result.model == "historical")].iloc[0]
        self.assertEqual(first.window_start, self.losses.index[4])
        self.assertEqual(first.window_end, self.losses.index[7])
        self.assertEqual(first["var"], 6)
        self.assertEqual(first.es, 7)
        self.assertEqual(first.loss, 8)

    def test_windows_have_identical_evaluation_dates(self):
        short = forecast_evaluation_dates(self.losses, 8, 14, 3, (0.75, 0.99))
        long = forecast_evaluation_dates(self.losses, 8, 14, 8, (0.75, 0.99))
        pd.testing.assert_series_equal(short.date, long.date)
        pd.testing.assert_series_equal(short.loss, long.loss)

    def test_inadequate_warmup_is_rejected(self):
        with self.assertRaises(ValueError):
            forecast_evaluation_dates(self.losses, 3, 10, 4, (0.75,))

    def test_later_evaluation_losses_do_not_change_today_forecast(self):
        original = forecast_evaluation_dates(self.losses, 8, 14, 4, (0.75,))
        changed = self.losses.copy()
        changed.iloc[8:] += 500
        modified = forecast_evaluation_dates(changed, 8, 14, 4, (0.75,))
        first = original.date.min()
        cols = ["model", "confidence", "var", "es"]
        pd.testing.assert_frame_equal(original.loc[original.date == first, cols], modified.loc[modified.date == first, cols])


if __name__ == "__main__":
    unittest.main()
