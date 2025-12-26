from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .artifacts import load_feature_order
from .data import load_dataset
from .env import run_policy
from .env_long_survival import evaluate_long_survival_model
from .model import LongSurvivalModel, MLP
from .scaler import StandardScaler


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Inference/backtest using saved model + scaler.")
    p.add_argument("--data", required=True, help="Path to BTCUSDT-15m-nn-features.csv")
    p.add_argument("--model", required=True, help="Path to best_model.npz")
    p.add_argument("--artifacts", required=True, help="Path to artifacts directory")
    p.add_argument("--strategy", choices=["walk_forward", "long_survival"], default="walk_forward")
    p.add_argument("--fee_rate", type=float, default=0.0004)
    p.add_argument("--slippage", type=float, default=0.0005)
    p.add_argument("--start_cash", type=float, default=1000.0)
    p.add_argument("--alpha_survival", type=float, default=2.0)
    p.add_argument("--beta_profit", type=float, default=1.0)
    p.add_argument("--mu_trades", type=float, default=0.5)
    p.add_argument("--nu_cost", type=float, default=1.0)
    p.add_argument("--penalty_bust", type=float, default=2.0)
    p.add_argument("--policy_mode", choices=["argmax", "softmax_sample"], default="argmax")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--cooldown_steps", type=int, default=0)
    p.add_argument("--bust_floor_pct", type=float, default=0.10)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    artifacts_dir = Path(args.artifacts)
    feature_order = load_feature_order(artifacts_dir / "features.json")
    scaler = StandardScaler.load(artifacts_dir / "scaler.json")

    dataset = load_dataset(Path(args.data), feature_order)
    features = scaler.transform(dataset.features)

    if args.strategy == "walk_forward":
        model = MLP.load(Path(args.model), input_dim=features.shape[1])
        metrics, _ = run_policy(model, features, dataset.opens, dataset.closes, args.fee_rate, args.slippage)
        print(
            "[infer] total_return={:.4f} dd={:.4f} trades={} cost_paid={:.4f}".format(
                metrics["total_return"],
                metrics["max_drawdown"],
                metrics["trades"],
                metrics["cost_paid"],
            )
        )
    else:
        model = LongSurvivalModel.load(Path(args.model), input_dim=features.shape[1])
        fitness, metrics = evaluate_long_survival_model(
            model,
            features,
            dataset.opens,
            dataset.closes,
            args.start_cash,
            args.fee_rate,
            args.slippage,
            args.alpha_survival,
            args.beta_profit,
            args.mu_trades,
            args.nu_cost,
            args.penalty_bust,
            open_times=_get_open_times(dataset.df),
            policy_mode=args.policy_mode,
            temperature=args.temperature,
            cooldown_steps=args.cooldown_steps,
            sample_seed=0,
            bust_floor_pct=args.bust_floor_pct,
        )
        print(
            "[infer] fitness={:.4f} final_usdt={:.4f} survival_ratio={:.4f} trades={}".format(
                fitness,
                metrics["final_usdt"],
                metrics["survival_ratio"],
                metrics["trades"],
            )
        )

    return 0


def _get_open_times(df):
    if "timestamp" in df.columns:
        return df["timestamp"].to_numpy()
    if "openTime" in df.columns:
        return df["openTime"].to_numpy()
    return None


if __name__ == "__main__":
    sys.exit(main())
