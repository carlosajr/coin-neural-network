import numpy as np

from trader_es.env import BUY, HOLD, SELL, simulate_actions


def test_execute_next_candle_and_trade_count():
    opens = np.array([10.0, 11.0, 12.0, 13.0])
    closes = np.array([11.0, 12.0, 11.0, 13.0])
    actions = np.array([BUY, HOLD, SELL])  # length n-1

    equity, rets, trades, cost_paid = simulate_actions(actions, opens, closes, fee_rate=0.0, slippage=0.0)

    assert len(equity) == len(opens)
    assert rets[0] == 0.0  # no trade on first candle
    # action at t=0 -> position on candle 1
    expected_ret_candle1 = (closes[1] - opens[1]) / opens[1]
    np.testing.assert_allclose(rets[1], expected_ret_candle1)
    # action HOLD keeps position for candle 2
    expected_ret_candle2 = (closes[2] - opens[2]) / opens[2]
    np.testing.assert_allclose(rets[2], expected_ret_candle2)
    assert trades == 2  # 0->long, long->short
    assert cost_paid == 0.0
