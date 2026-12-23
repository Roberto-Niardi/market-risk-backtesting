import unittest

import numpy as np
import pandas as pd
from scipy.stats import norm

from market_risk.risk import gaussian_var_es, historical_var_es, rolling_forecasts


class TestRiskEstimators(unittest.TestCase):
    def test_gaussian_standard_normal_formula(self):
        for alpha, expected_var, expected_es in ((0.95, 1.6448536269514722, 2.062712807507425), (0.99, 2.3263478740408408, 2.665214220345807)):
            with self.subTest(confidence=alpha):
                result = gaussian_var_es([-1.0, 0.0, 1.0], alpha)
                self.assertAlmostEqual(result.var, expected_var, places=12)
                self.assertAlmostEqual(result.es, expected_es, places=12)

    def test_gaussian_matches_sector_covariance_formula(self):
        returns = np.array([[0.01, 0.015], [0.02, -0.035], [-0.015, 0.0], [0.03, -0.01]])
        weights = np.array([0.6, 0.4])
        losses = -(returns @ weights)
        loss_mean = -(returns.mean(axis=0) @ weights)
        sigma = np.sqrt(weights @ np.cov(returns, rowvar=False, ddof=1) @ weights)
        alpha = 0.99
        z = norm.ppf(alpha)
        result = gaussian_var_es(losses, alpha)
        self.assertAlmostEqual(result.var, loss_mean + sigma * z, places=14)
        self.assertAlmostEqual(result.es, loss_mean + sigma * norm.pdf(z) / (1 - alpha), places=14)

    def test_constant_losses_and_no_zero_floor(self):
        for estimate in (gaussian_var_es, historical_var_es):
            self.assertEqual(estimate([-0.01, -0.01, -0.01], 0.95).var, -0.01)
            self.assertEqual(estimate([-0.01, -0.01, -0.01], 0.95).es, -0.01)

    def test_empirical_order_statistic_at_integer_tail_mass(self):
        losses = np.arange(1, 501)
        at_95 = historical_var_es(losses, 0.95)
        at_99 = historical_var_es(losses, 0.99)
        self.assertEqual(at_95.var, 475)
        self.assertEqual(at_95.es, 488)
        self.assertEqual(at_99.var, 495)
        self.assertEqual(at_99.es, 498)

    def test_empirical_fractional_tail_mass(self):
        result = historical_var_es([4, 1, 3, 2], 0.625)
        self.assertEqual(result.var, 3)
        self.assertAlmostEqual(result.es, (4 + 0.5 * 3) / 1.5)
        actual = historical_var_es(np.arange(1, 251), 0.99)
        self.assertEqual(actual.var, 248)
        self.assertAlmostEqual(actual.es, (250 + 249 + 0.5 * 248) / 2.5)

    def test_empirical_ties_at_var(self):
        result = historical_var_es([0, 1, 1, 1, 4], 0.6)
        self.assertEqual(result.var, 1)
        self.assertEqual(result.es, 2.5)

    def test_units_scaling_and_translation(self):
        losses = np.array([-0.03, -0.01, 0, 0.01, 0.03, 0.05])
        for estimate in (gaussian_var_es, historical_var_es):
            base = estimate(losses, 0.95)
            usd = estimate(100_000 * losses + 25, 0.95)
            self.assertAlmostEqual(usd.var, 100_000 * base.var + 25, places=9)
            self.assertAlmostEqual(usd.es, 100_000 * base.es + 25, places=9)

    def test_invalid_inputs(self):
        for estimate in (gaussian_var_es, historical_var_es):
            for sample in ([], [1, np.nan], [1, np.inf], [[1, 2]]):
                with self.subTest(estimate=estimate.__name__, sample=sample), self.assertRaises(ValueError):
                    estimate(sample, 0.95)
            for alpha in (0, 1, -0.1, 1.1, np.nan, np.inf):
                with self.subTest(estimate=estimate.__name__, alpha=alpha), self.assertRaises(ValueError):
                    estimate([1, 2], alpha)
        with self.assertRaises(ValueError):
            gaussian_var_es([1], 0.95)


class TestRollingForecasts(unittest.TestCase):
    def setUp(self):
        self.losses = pd.Series([1.0, 2.0, 3.0, 4.0, 50.0, 6.0], index=pd.date_range("2020-01-01", periods=6))

    def test_first_forecast_alignment_and_count(self):
        result = rolling_forecasts(self.losses, window=4, confidence_levels=(0.75,))
        self.assertEqual(len(result), 4)
        self.assertEqual(set(result.model), {"historical", "gaussian"})
        first = result[(result.date == self.losses.index[4]) & (result.model == "historical")].iloc[0]
        self.assertEqual(first.window_start, self.losses.index[0])
        self.assertEqual(first.window_end, self.losses.index[3])
        self.assertEqual(first["var"], 3)
        self.assertEqual(first.es, 4)
        self.assertNotIn("loss", result.columns)

    def test_current_and_future_losses_cannot_change_forecast(self):
        original = rolling_forecasts(self.losses, window=4, confidence_levels=(0.75, 0.99))
        changed = self.losses.copy()
        changed.iloc[4:] = [500, -1000]
        modified = rolling_forecasts(changed, window=4, confidence_levels=(0.75, 0.99))
        first_date = self.losses.index[4]
        pd.testing.assert_frame_equal(original[original.date == first_date], modified[modified.date == first_date])
        self.assertFalse(original[original.date > first_date]["es"].equals(modified[modified.date > first_date]["es"]))

    def test_rolling_is_equivalent_to_independent_fit(self):
        result = rolling_forecasts(self.losses, window=3, confidence_levels=(0.95, 0.99))
        for row in result.itertuples(index=False):
            previous = self.losses.loc[row.window_start:row.window_end]
            estimate = (gaussian_var_es if row.model == "gaussian" else historical_var_es)(previous, row.confidence)
            self.assertAlmostEqual(row.var, estimate.var)
            self.assertAlmostEqual(row.es, estimate.es)

    def test_invalid_rolling_configuration(self):
        for window in (0, 1, 6, 7, 2.5, True):
            with self.subTest(window=window), self.assertRaises(ValueError):
                rolling_forecasts(self.losses, window=window)
        with self.assertRaises(ValueError):
            rolling_forecasts(self.losses.iloc[::-1], window=4)
        with self.assertRaises(ValueError):
            rolling_forecasts(self.losses, window=4, confidence_levels=(0.99, 0.99))


if __name__ == "__main__":
    unittest.main()
