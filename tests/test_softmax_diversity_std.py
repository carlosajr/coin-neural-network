import numpy as np

from trader_es.env_long_survival import evaluate_long_survival_model
from trader_es.model import LongSurvivalModel


def test_softmax_sampling_changes_rewards():
    opens = np.array([10.0, 10.1, 10.2, 10.3])
    closes = opens.copy()
    feats = np.zeros((len(opens), 2))

    model = LongSurvivalModel(input_dim=feats.shape[1])

    fitness1, _ = evaluate_long_survival_model(
        model,
        feats,
        opens,
        closes,
        start_cash=100.0,
        fee_rate=0.0,
        slippage=0.0,
        alpha_survival=1.0,
        beta_profit=1.0,
        mu_trades=0.0,
        nu_cost=0.0,
        penalty_bust=0.0,
        policy_mode="softmax_sample",
        temperature=1.0,
        sample_seed=1,
    )

    fitness2, _ = evaluate_long_survival_model(
        model,
        feats,
        opens,
        closes,
        start_cash=100.0,
        fee_rate=0.0,
        slippage=0.0,
        alpha_survival=1.0,
        beta_profit=1.0,
        mu_trades=0.0,
        nu_cost=0.0,
        penalty_bust=0.0,
        policy_mode="softmax_sample",
        temperature=1.0,
        sample_seed=2,
    )

    assert fitness1 != fitness2
