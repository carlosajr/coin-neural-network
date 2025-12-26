from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .config import RunConfig
from .data import load_dataset
from .walk_forward import run_walk_forward


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evolution Strategies BTCUSDT trainer (15m).")
    p.add_argument("--data", required=True, help="Path to BTCUSDT-15m-nn-features.csv")
    p.add_argument("--out", default="runs/run_001", help="Output directory")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--strategy", choices=["walk_forward", "long_survival"], default="walk_forward")
    p.add_argument("--fee_rate", type=float, default=0.0004)
    p.add_argument("--slippage", type=float, default=0.0005)
    p.add_argument("--train_days", type=int, default=180)
    p.add_argument("--val_days", type=int, default=30)
    p.add_argument("--step_days", type=int, default=30)
    p.add_argument("--generations", type=int, default=50)
    p.add_argument("--pop_size", type=int, default=256)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--lambda_dd", type=float, default=0.5)
    p.add_argument("--mu_trades", type=float, default=0.5)
    p.add_argument("--nu_cost", type=float, default=1.0)
    p.add_argument("--start_cash", type=float, default=1000.0)
    p.add_argument("--alpha_survival", type=float, default=2.0)
    p.add_argument("--beta_profit", type=float, default=1.0)
    p.add_argument("--penalty_bust", type=float, default=2.0)
    p.add_argument("--policy_mode", choices=["argmax", "softmax_sample"], default="softmax_sample")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--cooldown_steps", type=int, default=0)
    p.add_argument("--bust_floor_pct", type=float, default=0.10)
    p.add_argument(
        "--features",
        type=str,
        default=None,
        help="Comma-separated feature columns. Must match the feature schema order.",
    )
    p.add_argument("--processes", type=int, default=1, help="Parallel processes for ES evaluation")
    p.add_argument(
        "--warm_start",
        action="store_true",
        help="Warm start each fold with best weights from previous fold.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume walk-forward from last completed fold (uses checkpoint).",
    )
    p.add_argument(
        "--init_model",
        type=str,
        default=None,
        help="Path to a saved model (.npz) to initialize fold 1 weights.",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    feat_list = [f.strip() for f in args.features.split(",")] if args.features else None
    cfg = RunConfig(
        data=args.data,
        out=args.out,
        seed=args.seed,
        strategy=args.strategy,
        fee_rate=args.fee_rate,
        slippage=args.slippage,
        train_days=args.train_days,
        val_days=args.val_days,
        step_days=args.step_days,
        generations=args.generations,
        pop_size=args.pop_size,
        sigma=args.sigma,
        lr=args.lr,
        lambda_dd=args.lambda_dd,
        mu_trades=args.mu_trades,
        nu_cost=args.nu_cost,
        start_cash=args.start_cash,
        alpha_survival=args.alpha_survival,
        beta_profit=args.beta_profit,
        penalty_bust=args.penalty_bust,
        policy_mode=args.policy_mode,
        temperature=args.temperature,
        cooldown_steps=args.cooldown_steps,
        bust_floor_pct=args.bust_floor_pct,
        features=feat_list,
        processes=args.processes,
        warm_start=args.warm_start,
        resume=args.resume,
        init_model=Path(args.init_model) if args.init_model else None,
    )

    np.random.seed(cfg.seed)
    dataset = load_dataset(cfg.data, cfg.features)
    print(f"Loaded dataset with {len(dataset.df)} rows and {len(dataset.feature_names)} features.")
    if cfg.strategy == "walk_forward":
        result = run_walk_forward(dataset, cfg)
        print("Finished. Aggregate metrics:", result["aggregate"])
    else:
        from .long_survival import run_long_survival

        metrics = run_long_survival(dataset, cfg)
        print(
            "Finished long_survival. fitness={:.4f} final_usdt={:.4f} survival_ratio={:.4f} trades={}".format(
                metrics["fitness"],
                metrics["final_usdt"],
                metrics["survival_ratio"],
                metrics["trades"],
            )
        )


if __name__ == "__main__":
    sys.exit(main())
