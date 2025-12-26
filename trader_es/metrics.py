from __future__ import annotations

import numpy as np


def max_drawdown(equity: np.ndarray) -> float:
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak
    return float(np.min(dd))


def sharpe_ratio(returns: np.ndarray, freq_per_year: float = 365 * 96) -> float:
    if returns.std() == 0:
        return 0.0
    return float(np.sqrt(freq_per_year) * returns.mean() / (returns.std() + 1e-8))


def compute_metrics(equity: np.ndarray, returns: np.ndarray, trades: int, cost_paid: float) -> dict:
    tr = float(equity[-1] - 1.0)
    mdd = max_drawdown(equity)
    shp = sharpe_ratio(returns)
    return {
        "total_return": tr,
        "max_drawdown": mdd,
        "sharpe": shp,
        "trades": trades,
        "cost_paid": float(cost_paid),
    }
