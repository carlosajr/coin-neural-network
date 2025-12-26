import numpy as np

from trader_es.env_long_survival import (
    FILL_BUY,
    FILL_SELL,
    STATE_FLAT,
    STATE_LONG,
    simulate_long_survival,
)


def test_long_survival_action_masking():
    opens = np.array([10.0, 11.0, 12.0, 13.0])
    closes = np.array([10.5, 11.5, 12.5, 13.5])
    feats = np.zeros((len(opens), 1))

    def policy(_, state):
        # Always pick the "trade" branch; env maps it based on state.
        return 0

    res = simulate_long_survival(
        opens, closes, feats, start_cash=1000.0, fee_rate=0.0, slippage=0.0, policy=policy
    )

    states = res["states"]
    fills = res["fills"]
    assert not np.any((states == STATE_FLAT) & (fills == FILL_SELL))
    assert not np.any((states == STATE_LONG) & (fills == FILL_BUY))
