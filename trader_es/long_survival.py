from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np

from .config import RunConfig
from .env_long_survival import evaluate_long_survival_model
from .es import ESLongSurvivalTrainer
from .artifacts import save_feature_order
from .features import normalize_global
from .model import LongSurvivalModel


def run_long_survival(dataset, cfg: RunConfig) -> Dict:
    features_norm, scaler = normalize_global(dataset.features)

    base_model = LongSurvivalModel(input_dim=features_norm.shape[1])
    trainer = ESLongSurvivalTrainer(
        base_model=base_model,
        sigma=cfg.sigma,
        lr=cfg.lr,
        pop_size=cfg.pop_size,
        alpha_survival=cfg.alpha_survival,
        beta_profit=cfg.beta_profit,
        mu_trades=cfg.mu_trades,
        nu_cost=cfg.nu_cost,
        penalty_bust=cfg.penalty_bust,
        fee_rate=cfg.fee_rate,
        slippage=cfg.slippage,
        start_cash=cfg.start_cash,
        processes=cfg.processes,
        seed=cfg.seed,
        out_dir=cfg.out,
        open_times=_get_open_times(dataset),
        policy_mode=cfg.policy_mode,
        temperature=cfg.temperature,
        cooldown_steps=cfg.cooldown_steps,
        bust_floor_pct=cfg.bust_floor_pct,
    )

    best_w, best_fit, best_metrics = trainer.train(features_norm, dataset.opens, dataset.closes, cfg.generations)

    # Re-evaluate best weights to ensure metrics are aligned and reproducible
    best_model = LongSurvivalModel(input_dim=features_norm.shape[1])
    best_model.from_vector(best_w)
    fitness, metrics = evaluate_long_survival_model(
        best_model,
        features_norm,
        dataset.opens,
        dataset.closes,
        cfg.start_cash,
        cfg.fee_rate,
        cfg.slippage,
        cfg.alpha_survival,
        cfg.beta_profit,
        cfg.mu_trades,
        cfg.nu_cost,
        cfg.penalty_bust,
        open_times=_get_open_times(dataset),
        policy_mode=cfg.policy_mode,
        temperature=cfg.temperature,
        cooldown_steps=cfg.cooldown_steps,
        sample_seed=cfg.seed,
        bust_floor_pct=cfg.bust_floor_pct,
    )
    metrics["fitness"] = fitness

    out_dir: Path = cfg.out
    best_model.save(out_dir / "best_model.npz")
    _save_equity(out_dir / "equity_curve.csv", metrics.get("equity_curve"))
    _save_report(out_dir / "report.json", metrics, scaler, best_fit)
    artifacts_dir = out_dir / "artifacts"
    scaler.save(artifacts_dir / "scaler.json")
    save_feature_order(artifacts_dir / "features.json", dataset.feature_names)
    try:
        _save_plot(out_dir / "plot.png", metrics.get("equity_curve"))
    except Exception as exc:  # pragma: no cover - plotting optional
        print(f"[plot] failed: {exc}")

    return metrics


def _save_report(path: Path, metrics: Dict, scaler, best_fit: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "best_fitness": float(best_fit),
        "best_final_usdt": float(metrics.get("final_usdt", 0.0)),
        "best_survival_steps": int(metrics.get("steps_survived", 0)),
        "survival_ratio": float(metrics.get("survival_ratio", 0.0)),
        "trades": int(metrics.get("trades", 0)),
        "cost_paid": float(metrics.get("cost_paid", 0.0)),
        "return_multiple": float(metrics.get("return_multiple", 0.0)),
        "busted": bool(metrics.get("busted", False)),
        "mean": scaler.mean.tolist() if scaler.mean is not None else [],
        "std": scaler.std.tolist() if scaler.std is not None else [],
    }
    with path.open("w") as f:
        json.dump(report, f, indent=2)


def _save_equity(path: Path, equity):
    if equity is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.asarray(equity), delimiter=",")


def _save_plot(path: Path, equity):
    if equity is None:
        return
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 4))
    plt.plot(equity, label="Equity")
    plt.title("Equity Curve (long survival)")
    plt.xlabel("Step")
    plt.ylabel("USDT")
    plt.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _get_open_times(dataset):
    if "timestamp" in dataset.df.columns:
        return dataset.df["timestamp"].to_numpy()
    if "openTime" in dataset.df.columns:
        return dataset.df["openTime"].to_numpy()
    return None
