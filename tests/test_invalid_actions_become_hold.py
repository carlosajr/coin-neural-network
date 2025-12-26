import numpy as np

from trader_es.env_long_survival import simulate_long_survival


def test_invalid_actions_turn_into_hold():
    opens = np.array([10.0, 10.1, 10.2])
    closes = np.array([10.05, 10.15, 10.25])
    feats = np.zeros((len(opens), 1))

    def policy(_, __):
        return 5  # invalid -> should be treated as HOLD

    res = simulate_long_survival(
        opens, closes, feats, start_cash=50.0, fee_rate=0.001, slippage=0.001, policy=policy
    )

    assert res["trades"] == 0
    assert res["cost_paid"] == 0
    assert res["final_usdt"] == 50.0
    assert not res["busted"]
