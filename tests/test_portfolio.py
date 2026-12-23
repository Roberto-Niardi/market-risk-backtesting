import unittest

import numpy as np
import pandas as pd

from market_risk.portfolio import portfolio_losses, portfolio_statistics, portfolio_weights


class TestPortfolio(unittest.TestCase):
    def setUp(self):
        self.returns = pd.DataFrame({"A": [0.02, -0.04, 0.01], "B": [0.00, 0.02, 0.03]})

    def test_equal_weighted_pnl_and_sign(self):
        losses = portfolio_losses(self.returns)
        np.testing.assert_allclose(losses["portfolio_return"], [0.01, -0.01, 0.02])
        np.testing.assert_allclose(losses["loss"], [-0.01, 0.01, -0.02])
        np.testing.assert_allclose(losses["loss_usd"], [-1000, 1000, -2000])

    def test_weights_align_by_label(self):
        weights = pd.Series({"B": 0.75, "A": 0.25})
        np.testing.assert_allclose(portfolio_losses(self.returns, weights)["portfolio_return"], [0.005, 0.005, 0.025])

    def test_invalid_weights_are_rejected(self):
        for weights in (pd.Series({"A": 0.2, "B": 0.2}), pd.Series({"A": 1.1, "B": -0.1}), pd.Series({"A": 0.5, "C": 0.5})):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                portfolio_weights(self.returns, weights)

    def test_invalid_returns_and_notional_are_rejected(self):
        for value in (np.nan, np.inf, -1.01):
            with self.subTest(value=value), self.assertRaises(ValueError):
                portfolio_losses(pd.DataFrame({"A": [value]}))
        with self.assertRaises(ValueError):
            portfolio_losses(self.returns, notional=0)

    def test_covariance_formula_and_risk_contributions(self):
        stats = portfolio_statistics(self.returns)
        self.assertAlmostEqual(stats["daily_volatility"], self.returns.mean(axis=1).std(ddof=1))
        self.assertAlmostEqual(stats["volatility_contributions"].sum(), stats["daily_volatility"])
        self.assertLessEqual(stats["daily_volatility"], stats["weighted_standalone_volatility"])

    def test_perfectly_offsetting_returns(self):
        frame = pd.DataFrame({"A": [0.01, -0.01], "B": [-0.01, 0.01]})
        stats = portfolio_statistics(frame)
        self.assertAlmostEqual(stats["daily_volatility"], 0.0)
        self.assertIsNone(stats["volatility_contributions"])


if __name__ == "__main__":
    unittest.main()
