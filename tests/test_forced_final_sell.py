import numpy as np

from trader_es.env_long_survival import simulate_long_survival


def test_forced_final_sell():
    opens = np.array([10.0, 10.5, 11.0])
    closes = np.array([10.2, 10.6, 11.1])
    feats = np.zeros((len(opens), 1))

    def policy(_, state):
        # Buy on first step, then hold the long position.
        return 0 if state == 0 else 1

    res = simulate_long_survival(
        opens, closes, feats, start_cash=100.0, fee_rate=0.0, slippage=0.0, policy=policy
    )

    assert res["final_btc"] == 0.0  # forced to sell at the end
    assert res["final_usdt"] > 0.0
    np.testing.assert_allclose(res["equity_curve"][-1], res["final_usdt"])
