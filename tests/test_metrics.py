import numpy as np

from trader_es.metrics import compute_metrics


def test_metrics_basic():
    equity = np.array([1.0, 1.1, 1.05, 1.2])
    rets = np.array([0.0, 0.1, -0.0454545, 0.142857])
    res = compute_metrics(equity, rets, trades=2, cost_paid=0.01)
    assert abs(res["total_return"] - 0.2) < 1e-6
    assert res["max_drawdown"] < 0  # drawdown negative
    assert res["trades"] == 2
    assert res["cost_paid"] == 0.01
