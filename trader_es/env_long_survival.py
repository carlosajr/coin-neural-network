from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np

# State identifiers
STATE_FLAT = 0
STATE_LONG = 1

# Policy outputs (interpreted per state; invalid values become HOLD)
ACTION_BUY = 0
ACTION_HOLD = 1
# For long state, the same index 0 means SELL (two-head model); keep alias for clarity.
ACTION_SELL = 0

# Executed fills for tracing
FILL_HOLD = 0
FILL_BUY = 1
FILL_SELL = -1


def simulate_long_survival(
    opens: np.ndarray,
    closes: np.ndarray,
    features: np.ndarray,
    start_cash: float,
    fee_rate: float,
    slippage: float,
    policy: Callable[[np.ndarray, int, int], int],
    open_times: np.ndarray | None = None,
    cooldown_steps: int = 0,
    bust_floor_pct: float = 0.10,
) -> Dict:
    """
    Simulate long-only, all-in strategy. Decision at t executes at open[t+1].
    """
    n = len(opens)
    if n < 2:
        raise ValueError("Need at least two candles for execution at t+1.")
    if len(closes) != n or len(features) != n:
        raise ValueError("opens/closes/features must have the same length.")

    usdt = float(start_cash)
    btc = 0.0
    cost_rate = fee_rate + slippage
    trades = 0
    cost_paid = 0.0
    state = STATE_FLAT

    equity_curve = np.zeros(n, dtype=float)
    actions = np.zeros(n - 1, dtype=int)
    states = np.zeros(n - 1, dtype=int)
    fills = np.full(n - 1, FILL_HOLD, dtype=int)
    buy_count = 0
    sell_count = 0
    hold_count = 0

    busted = False
    steps_surv = n - 1
    final_usdt = usdt
    bust_step = None
    bust_open_time = None
    bust_iso = None

    buy_cooldown = 0
    sell_cooldown = 0
    bust_floor = bust_floor_pct * start_cash

    for t in range(n - 1):
        equity_usdt = usdt if state == STATE_FLAT else btc * closes[t]
        equity_curve[t] = equity_usdt

        if equity_usdt <= bust_floor:
            busted = True
            steps_surv = t
            final_usdt = max(0.0, equity_usdt)
            equity_curve[t:] = final_usdt
            bust_step = t
            usdt = final_usdt if state == STATE_FLAT else 0.0
            btc = 0.0
            if open_times is not None and len(open_times) > t:
                bust_open_time = int(np.int64(open_times[t]) // 1_000_000)
                try:
                    bust_iso = np.datetime_as_string(open_times[t], timezone="UTC")  # type: ignore[arg-type]
                except Exception:
                    bust_iso = None
            break

        states[t] = state
        # Call policy; accept functions with 2 or 3 args for backward compatibility
        try:
            raw_action = int(policy(features[t], state, t))
        except TypeError:
            raw_action = int(policy(features[t], state))
        if raw_action not in (ACTION_BUY, ACTION_HOLD, ACTION_SELL):
            raw_action = ACTION_HOLD
        actions[t] = raw_action

        if state == STATE_FLAT:
            can_buy = buy_cooldown <= 0
            if raw_action == ACTION_BUY and usdt > 0 and can_buy:
                price = opens[t + 1]
                usdt_spent = usdt
                cost = cost_rate * usdt_spent
                cost_paid += cost
                trades += 1
                buy_count += 1
                btc = max(0.0, (usdt_spent - cost) / price)
                usdt = 0.0
                state = STATE_LONG
                fills[t] = FILL_BUY
                sell_cooldown = cooldown_steps
            else:
                hold_count += 1
        else:
            can_sell = sell_cooldown <= 0
            if raw_action == ACTION_SELL and btc > 0 and can_sell:
                price = opens[t + 1]
                gross = btc * price
                cost = cost_rate * gross
                cost_paid += cost
                trades += 1
                sell_count += 1
                usdt = max(0.0, gross - cost)
                btc = 0.0
                state = STATE_FLAT
                fills[t] = FILL_SELL
                buy_cooldown = cooldown_steps
            else:
                hold_count += 1

        if buy_cooldown > 0:
            buy_cooldown -= 1
        if sell_cooldown > 0:
            sell_cooldown -= 1

    if not busted:
        equity_curve[-1] = usdt if state == STATE_FLAT else btc * closes[-1]
        if state == STATE_LONG:
            price = opens[-1]
            gross = btc * price
            cost = cost_rate * gross
            cost_paid += cost
            trades += 1
            sell_count += 1
            usdt = max(0.0, gross - cost)
            btc = 0.0
            if fills[-1] == FILL_HOLD:
                fills[-1] = FILL_SELL
        final_usdt = usdt
        equity_curve[-1] = final_usdt
        steps_surv = n - 1
        if final_usdt <= bust_floor:
            busted = True
            bust_step = n - 1
            final_usdt = max(0.0, final_usdt)
            equity_curve[-1] = final_usdt

    return {
        "equity_curve": equity_curve,
        "actions": actions,
        "states": states,
        "fills": fills,
        "trades": buy_count + sell_count,
        "cost_paid": float(cost_paid),
        "steps_survived": steps_surv,
        "steps_surv": steps_surv,
        "final_usdt": float(final_usdt),
        "final_btc": float(btc),
        "busted": busted,
        "bust_step": None if bust_step is None else int(bust_step),
        "bust_open_time": None if bust_open_time is None else int(bust_open_time),
        "bust_iso": bust_iso,
        "action_counts": {"buy": buy_count, "sell": sell_count, "hold": hold_count},
    }


def evaluate_long_survival_model(
    model,
    features: np.ndarray,
    opens: np.ndarray,
    closes: np.ndarray,
    start_cash: float,
    fee_rate: float,
    slippage: float,
    alpha_survival: float,
    beta_profit: float,
    mu_trades: float,
    nu_cost: float,
    penalty_bust: float,
    open_times: np.ndarray | None = None,
    policy_mode: str = "argmax",
    temperature: float = 1.0,
    sample_seed: int | None = None,
    cooldown_steps: int = 0,
    bust_floor_pct: float = 0.10,
) -> Tuple[float, Dict]:
    """
    Run one episode and compute fitness + metrics.
    """

    rng = np.random.default_rng(sample_seed)

    def policy(feat_t: np.ndarray, state: int, step: int) -> int:
        return int(
            model.select_action(
                feat_t,
                state,
                policy_mode=policy_mode,
                temperature=temperature,
                rng=rng,
            )
        )

    sim = simulate_long_survival(
        opens,
        closes,
        features,
        start_cash,
        fee_rate,
        slippage,
        policy,
        open_times=open_times,
        cooldown_steps=cooldown_steps,
        bust_floor_pct=bust_floor_pct,
    )
    if open_times is not None and sim.get("bust_step") is not None and sim.get("bust_open_time") is None:
        step = sim["bust_step"]
        if step is not None and step < len(open_times):
            sim["bust_open_time"] = int(np.int64(open_times[step]) // 1_000_000)
            try:
                sim["bust_iso"] = np.datetime_as_string(open_times[step], timezone="UTC")  # type: ignore[arg-type]
            except Exception:
                pass

    n_steps = max(1, len(opens) - 1)
    survival_ratio = sim["steps_survived"] / n_steps
    ret = max(sim["final_usdt"] / start_cash, 1e-9)
    fitness = (
        alpha_survival * survival_ratio
        + beta_profit * np.log(ret)
        - mu_trades * (sim["trades"] / n_steps)
        - nu_cost * (sim["cost_paid"] / start_cash)
    )
    if sim["busted"]:
        fitness -= penalty_bust

    metrics = {
        **sim,
        "survival_ratio": survival_ratio,
        "return_multiple": ret,
        "fitness": float(fitness),
    }
    return float(fitness), metrics
