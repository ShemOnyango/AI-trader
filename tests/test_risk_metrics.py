# tests/test_risk_metrics.py
import unittest
import pandas as pd
import numpy as np
from src.analysis.risk_metrics import RiskMetrics

class TestRiskMetrics(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        self.returns = pd.Series(np.random.normal(0.001, 0.02, 1000))
        self.equity = (1 + self.returns).cumprod()
        
    def test_var_calculation(self):
        var = RiskMetrics.calculate_var(self.returns, 0.95)
        self.assertAlmostEqual(var, -0.0295, places=4)

    def test_cvar_calculation(self):
        cvar = RiskMetrics.calculate_cvar(self.returns, 0.95)
        self.assertAlmostEqual(cvar, -0.0375, places=4)

    def test_drawdown_calculation(self):
        max_dd, dd_duration, recovery = RiskMetrics.calculate_max_drawdown(self.equity)
        self.assertAlmostEqual(max_dd, -0.34, places=2)

    def test_risk_adjusted_metrics(self):
        metrics = RiskMetrics.calculate_risk_adjusted_metrics(self.returns)
        self.assertAlmostEqual(metrics['sharpe'], 1.06, places=2)

        
if __name__ == '__main__':
    unittest.main()