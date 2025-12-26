import numpy as np

from trader_es.env_long_survival import simulate_long_survival, ACTION_BUY


def test_bust_floor_triggers_at_threshold():
    opens = np.array([10.0, 10.0, 10.0, 10.0])
    closes = np.array([10.0, 10.0, 10.0, 10.0])
    feats = np.zeros((len(opens), 1))

    def policy(_, state, __):
        return ACTION_BUY

    res = simulate_long_survival(
        opens,
        closes,
        feats,
        start_cash=10.0,
        fee_rate=0.6,  # heavy fee to force equity drop
        slippage=0.0,
        policy=policy,
        bust_floor_pct=0.10,
    )

    assert res["busted"] is True
    assert res["final_usdt"] <= 1.0  # 10% of start_cash
