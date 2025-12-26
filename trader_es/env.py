from __future__ import annotations

import numpy as np

from .metrics import compute_metrics
from .model import MLP

SELL, HOLD, BUY = 0, 1, 2


def simulate_actions(
    actions: np.ndarray, opens: np.ndarray, closes: np.ndarray, fee_rate: float, slippage: float
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """
    Vectorized backtest where action at t affects position starting candle t+1.
    """
    n = len(opens)
    if len(closes) != n:
        raise ValueError("opens and closes must have same length")
    if len(actions) != n - 1:
        raise ValueError("actions length must be n-1 (decision at t executes t+1)")
    equity = np.ones(n, dtype=float)
    returns = np.zeros(n, dtype=float)
    pos = np.zeros(n, dtype=float)
    cost_paid = 0.0
    trades = 0
    cost_rate = fee_rate + slippage

    for t in range(1, n):
        act = actions[t - 1]
        if act == BUY:
            desired = 1.0
        elif act == SELL:
            desired = -1.0
        else:
            desired = pos[t - 1]

        pos[t] = desired
        delta = desired - pos[t - 1]
        if delta != 0:
            trades += 1
        cost = cost_rate * abs(delta)
        cost_paid += cost
        ret = pos[t] * ((closes[t] - opens[t]) / opens[t]) - cost
        returns[t] = ret
        equity[t] = equity[t - 1] * (1.0 + ret)

    return equity, returns, trades, cost_paid


def run_policy(
    model: MLP, features: np.ndarray, opens: np.ndarray, closes: np.ndarray, fee_rate: float, slippage: float
) -> tuple[dict, np.ndarray]:
    logits = model.forward(features)
    actions = logits.argmax(axis=1)[:-1]  # last action would not execute
    equity, rets, trades, cost_paid = simulate_actions(actions, opens, closes, fee_rate, slippage)
    metrics = compute_metrics(equity, rets, trades, cost_paid)
    metrics["equity_curve"] = equity
    metrics["returns"] = rets
    return metrics, actions
