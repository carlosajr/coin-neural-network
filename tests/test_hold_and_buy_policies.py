import numpy as np

from trader_es.env_long_survival import simulate_long_survival, ACTION_BUY, ACTION_HOLD


def test_always_hold():
    opens = np.array([10.0, 10.1, 10.2, 10.3])
    closes = np.array([10.0, 10.1, 10.2, 10.3])
    feats = np.zeros((len(opens), 1))

    def policy(_, __):
        return ACTION_HOLD

    res = simulate_long_survival(
        opens, closes, feats, start_cash=100.0, fee_rate=0.001, slippage=0.001, policy=policy
    )

    assert res["action_counts"]["buy"] == 0
    assert res["action_counts"]["sell"] == 0
    assert res["trades"] == 0
    assert res["cost_paid"] == 0
    assert res["final_usdt"] == 100.0
    # holds counted for each decision step
    assert res["action_counts"]["hold"] == len(opens) - 1


def test_buy_then_hold_until_forced_sell():
    opens = np.array([10.0, 10.1, 10.2, 10.3])
    closes = np.array([10.0, 10.1, 10.2, 10.3])
    feats = np.zeros((len(opens), 1))

    def policy(_, state):
        # Buy first opportunity, then hold until forced sell at the end.
        if not hasattr(policy, "did_buy"):
            policy.did_buy = True
            return ACTION_BUY
        return ACTION_HOLD

    res = simulate_long_survival(
        opens, closes, feats, start_cash=100.0, fee_rate=0.001, slippage=0.001, policy=policy
    )

    assert res["action_counts"]["buy"] == 1
    assert res["action_counts"]["sell"] == 1  # forced final exit
    assert res["trades"] == 2
    assert res["cost_paid"] > 0
    assert res["final_usdt"] > 0
