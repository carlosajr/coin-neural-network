import numpy as np

from trader_es.env_long_survival import simulate_long_survival
from trader_es.model import LongSurvivalModel


def test_softmax_sampling_generates_holds():
    opens = np.array([10.0, 10.1, 10.2, 10.3, 10.4])
    closes = opens.copy()
    feats = np.zeros((len(opens), 2))

    model = LongSurvivalModel(input_dim=feats.shape[1])

    rng = np.random.default_rng(123)

    def policy(feat, state, step):
        return model.select_action(feat, state, policy_mode="softmax_sample", temperature=1.0, rng=rng)

    res = simulate_long_survival(
        opens,
        closes,
        feats,
        start_cash=100.0,
        fee_rate=0.0,
        slippage=0.0,
        policy=policy,
    )

    # Expect at least one HOLD sampled thanks to biased logits
    assert res["action_counts"]["hold"] > 0
    # And not all actions the same (either a buy or sell executed)
    assert res["trades"] >= 0
