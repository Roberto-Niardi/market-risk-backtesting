import unittest

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from market_risk.backtest import (
    bootstrap_mean_intervals, circular_block_bootstrap_means, compare_quantile_scores,
    coverage_statistics, es_residual, evaluate_group, join_realized_losses, quantile_loss,
    stress_description,
)
from market_risk.risk import rolling_forecasts


class TestBacktestMeasures(unittest.TestCase):
    def test_asymmetric_pinball_score(self):
        score = quantile_loss([3, -1, 1], [1, 1, 1], 0.95)
        np.testing.assert_allclose(score, [1.9, 0.1, 0.0])

    def test_es_residual_ties_and_discrete_distribution(self):
        losses = [0, 1, 1, 1, 4]
        residual = es_residual(losses, [1] * 5, [2.5] * 5, 0.6)
        self.assertAlmostEqual(residual.mean(), 0)
        self.assertAlmostEqual(es_residual(losses, [1] * 5, [2] * 5, 0.6).mean(), 0.5)
        with self.assertRaises(ValueError):
            es_residual(losses, [1] * 5, [0.9] * 5, 0.6)

    def test_exact_binomial_and_kupiec_when_rate_matches(self):
        hits = [0] * 19 + [1]
        stats = coverage_statistics(hits, 0.95)
        self.assertEqual(stats["breaches"], 1)
        self.assertAlmostEqual(stats["expected_breaches"], 1)
        self.assertAlmostEqual(stats["binomial_p"], binomtest(1, 20, 0.05).pvalue)
        self.assertAlmostEqual(stats["kupiec_lr"], 0)

    def test_transition_counts_and_joint_likelihood_identity(self):
        stats = coverage_statistics([0, 0, 1, 1, 0], 0.75)
        self.assertEqual([stats[k] for k in ("n00", "n01", "n10", "n11")], [1, 1, 1, 1])
        self.assertAlmostEqual(stats["p01"], 0.5)
        self.assertAlmostEqual(stats["p11"], 0.5)
        self.assertAlmostEqual(stats["lr_ind"], 0)
        self.assertAlmostEqual(stats["lr_cc"], stats["lr_uc_transitions"] + stats["lr_ind"])

    def test_clustered_violations_even_if_count_correct(self):
        stats = coverage_statistics([0] * 45 + [1] * 5 + [0] * 45 + [1] * 5, 0.90)
        self.assertAlmostEqual(stats["breach_rate"], 0.1)
        self.assertAlmostEqual(stats["kupiec_p"], 1)
        self.assertLess(stats["ind_p"], 0.01)
        self.assertLess(stats["cc_p"], 0.01)

    def test_zero_or_all_violations_and_single_observation(self):
        for hits in ([0] * 100, [1] * 100, [0]):
            stats = coverage_statistics(hits, 0.95)
            self.assertTrue(np.isfinite(stats["kupiec_lr"]))
            self.assertTrue(np.isnan(stats["ind_p"]))
            self.assertTrue(np.isnan(stats["cc_p"]))
        with self.assertRaises(ValueError):
            coverage_statistics([0, 0.5, 1], 0.95)

    def test_bootstrap_seed_and_pairing(self):
        x = np.arange(10.0)
        data = np.column_stack([x, 2 * x + 3])
        draw = circular_block_bootstrap_means(data, 3, 50, 42)
        np.testing.assert_array_equal(draw, circular_block_bootstrap_means(data, 3, 50, 42))
        np.testing.assert_allclose(draw[:, 1], 2 * draw[:, 0] + 3)
        whole = circular_block_bootstrap_means(x, 10, 10, 42)
        np.testing.assert_allclose(whole[:, 0], x.mean())
        lo, hi = bootstrap_mean_intervals(np.ones(10), 3, 10)
        self.assertEqual((lo[0], hi[0]), (1, 1))


class TestBacktestAlignment(unittest.TestCase):
    def setUp(self):
        self.losses = pd.Series([1., 2., 3., 4., 5., 6., 7., 8.], index=pd.date_range("2008-12-27", periods=8))
        self.forecasts = rolling_forecasts(self.losses, window=3, confidence_levels=(0.75,))

    def test_join_by_date_not_row_order(self):
        joined = join_realized_losses(self.forecasts.iloc[::-1], self.losses)
        np.testing.assert_allclose(joined.loss.to_numpy(), self.losses.reindex(joined.date).to_numpy())
        with self.assertRaises(ValueError):
            join_realized_losses(self.forecasts, self.losses.iloc[:-1])
        with self.assertRaises(ValueError):
            join_realized_losses(pd.concat([self.forecasts, self.forecasts.iloc[:1]]), self.losses)

    def test_strict_exceedance_with_ties(self):
        joined = join_realized_losses(self.forecasts, self.losses)
        group = joined[joined.model == "gaussian"].copy()
        group["var"] = group.loss
        group["es"] = group.loss + 1
        result = evaluate_group(group, bootstrap=False)
        self.assertEqual(result["breaches"], 0)
        self.assertEqual(result["ties_at_var"], len(group))
        self.assertTrue(np.isnan(result["mean_loss_on_breaches"]))

    def test_paired_score_comparison_requires_matching_dates(self):
        joined = join_realized_losses(self.forecasts, self.losses)
        identical = joined.copy()
        identical["var"] = identical["loss"] - 1
        scores = compare_quantile_scores(identical, block_length=2, repetitions=30)
        self.assertEqual(scores.mean_historical_minus_gaussian.iloc[0], 0)
        self.assertEqual(scores.ci_low.iloc[0], 0)
        with self.assertRaises(ValueError):
            compare_quantile_scores(joined.iloc[1:], block_length=2, repetitions=30)

    def test_crisis_and_complement_are_descriptive(self):
        joined = join_realized_losses(self.forecasts, self.losses)
        stress = stress_description(joined, 2008)
        self.assertEqual(set(stress.period), {"2008", "outside_2008"})
        self.assertNotIn("ind_p", stress.columns)
        self.assertEqual(stress.observations.sum(), len(joined))


if __name__ == "__main__":
    unittest.main()
