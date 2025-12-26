import numpy as np

from trader_es.env_long_survival import simulate_long_survival, ACTION_BUY, ACTION_HOLD


def test_trade_counting_and_forced_sell():
    opens = np.array([10.0, 10.5, 11.0, 11.5])
    closes = np.array([10.1, 10.6, 11.1, 11.6])
    feats = np.zeros((len(opens), 1))

    def policy(_, state):
        # Buy on the first step only, then hold; final SELL is forced by the env.
        if policy.called:
            return ACTION_HOLD
        policy.called = True
        return ACTION_BUY

    policy.called = False

    res = simulate_long_survival(
        opens, closes, feats, start_cash=100.0, fee_rate=0.001, slippage=0.001, policy=policy
    )

    assert res["trades"] == 2  # one buy, one forced sell
    assert res["final_btc"] == 0.0
    assert res["cost_paid"] > 0
    assert res["final_usdt"] > 0
