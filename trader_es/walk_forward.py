from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from .config import RunConfig
from .data import Dataset, make_walk_forward_splits
from .env import run_policy
from .es import ESTrainer
from .artifacts import save_feature_order
from .features import normalize_train_val
from .model import MLP
from .scaler import StandardScaler


def run_walk_forward(dataset: Dataset, cfg: RunConfig) -> Dict:
    splits = make_walk_forward_splits(len(dataset.features), cfg.train_days, cfg.val_days, cfg.step_days)
    if not splits:
        raise ValueError("Not enough data for requested walk-forward setup.")

    out_dir: Path = cfg.out
    folds_dir = out_dir / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "checkpoint.json"

    fold_reports: List[Dict] = []
    best_val = -np.inf
    best_weights = None
    best_fold_idx = -1
    best_val_equity = None
    best_scaler = None
    best_weights_path = None
    best_val_equity_path = None
    best_scaler_path = None
    prev_fold_best_w = None
    start_fold = 0

    if cfg.resume and checkpoint_path.exists():
        state = _load_checkpoint(checkpoint_path)
        fold_reports = state.get("fold_reports", [])
        best_val = state.get("best_val", best_val)
        best_fold_idx = state.get("best_fold_idx", best_fold_idx)
        best_weights_path = state.get("best_weights_path")
        best_val_equity_path = state.get("best_val_equity_path")
        best_scaler_path = state.get("best_scaler_path")
        prev_fold_best_path = state.get("prev_fold_best_path")
        start_fold = int(state.get("completed_folds", 0))
        if prev_fold_best_path:
            prev_fold_best_w = _load_weights(Path(prev_fold_best_path), dataset.features.shape[1])
        if best_weights_path:
            best_weights = _load_weights(Path(best_weights_path), dataset.features.shape[1])
        print(f"[WF] Resume enabled. Completed folds: {start_fold}/{len(splits)}")

    init_weights = None
    if cfg.init_model is not None and start_fold == 0:
        init_weights = _load_weights(cfg.init_model, dataset.features.shape[1])

    for fold_idx, (tr_s, tr_e, va_s, va_e) in enumerate(splits):
        if fold_idx < start_fold:
            continue
        print(f"\n[WF] Fold {fold_idx+1}/{len(splits)} train {tr_s}-{tr_e} val {va_s}-{va_e}")
        feat_train = dataset.features[tr_s:tr_e]
        feat_val = dataset.features[va_s:va_e]
        opens_train = dataset.opens[tr_s:tr_e]
        opens_val = dataset.opens[va_s:va_e]
        closes_train = dataset.closes[tr_s:tr_e]
        closes_val = dataset.closes[va_s:va_e]

        feat_train_n, feat_val_n, scaler = normalize_train_val(feat_train, feat_val)

        base_model = MLP(input_dim=feat_train_n.shape[1])
        if cfg.warm_start and prev_fold_best_w is not None:
            base_model.from_vector(prev_fold_best_w)
            print("[WF] Warm start enabled (prev fold weights).")
        elif init_weights is not None and fold_idx == 0:
            base_model.from_vector(init_weights)
            print("[WF] Init model loaded for fold 1.")
        trainer = ESTrainer(
            base_model=base_model,
            sigma=cfg.sigma,
            lr=cfg.lr,
            pop_size=cfg.pop_size,
            lambda_dd=cfg.lambda_dd,
            mu_trades=cfg.mu_trades,
            nu_cost=cfg.nu_cost,
            fee_rate=cfg.fee_rate,
            slippage=cfg.slippage,
            processes=cfg.processes,
            seed=cfg.seed + fold_idx,
        )

        best_w, best_fit = trainer.train(feat_train_n, opens_train, closes_train, cfg.generations)
        if cfg.warm_start:
            prev_fold_best_w = best_w.copy()
        model = MLP(input_dim=feat_train_n.shape[1])
        model.from_vector(best_w)

        train_metrics, _ = run_policy(model, feat_train_n, opens_train, closes_train, cfg.fee_rate, cfg.slippage)
        val_metrics, _ = run_policy(model, feat_val_n, opens_val, closes_val, cfg.fee_rate, cfg.slippage)

        fold_report = {
            "fold": fold_idx,
            "train": _strip_large(train_metrics),
            "val": _strip_large(val_metrics),
            "mean": scaler.mean.tolist() if scaler.mean is not None else [],
            "std": scaler.std.tolist() if scaler.std is not None else [],
        }
        fold_reports.append(fold_report)
        print(
            f"[WF] fold {fold_idx+1} val_return={val_metrics['total_return']:.4f} "
            f"dd={val_metrics['max_drawdown']:.4f} trades={val_metrics['trades']}"
        )

        if val_metrics["total_return"] > best_val:
            best_val = val_metrics["total_return"]
            best_weights = best_w
            best_fold_idx = fold_idx
            best_val_equity = val_metrics["equity_curve"]
            best_scaler = scaler
            best_weights_path = str(folds_dir / f"fold_{fold_idx}_best_model.npz")
            best_val_equity_path = str(folds_dir / f"fold_{fold_idx}_equity.csv")
            best_scaler_path = str(folds_dir / f"fold_{fold_idx}_scaler.json")

        _save_fold_artifacts(
            folds_dir,
            fold_idx,
            best_w,
            val_metrics["equity_curve"],
            scaler,
            dataset.features.shape[1],
        )
        _save_checkpoint(
            checkpoint_path,
            fold_idx + 1,
            fold_reports,
            best_val,
            best_fold_idx,
            best_weights_path,
            best_val_equity_path,
            best_scaler_path,
            str(folds_dir / f"fold_{fold_idx}_best_model.npz"),
        )

    agg = aggregate_reports(fold_reports)
    result = {
        "folds": fold_reports,
        "aggregate": agg,
        "best_fold": best_fold_idx,
    }

    if best_weights is None and best_weights_path is not None:
        best_weights = _load_weights(Path(best_weights_path), dataset.features.shape[1])
    if best_val_equity is None and best_val_equity_path is not None:
        best_val_equity = np.loadtxt(best_val_equity_path, delimiter=",")
    if best_scaler is None and best_scaler_path is not None:
        best_scaler = StandardScaler.load(Path(best_scaler_path))

    if best_weights is not None:
        model = MLP(input_dim=dataset.features.shape[1])
        model.from_vector(best_weights)
        model.save(out_dir / "best_model.npz")
        _save_equity(out_dir / "equity_curve.csv", best_val_equity)
        _save_report(out_dir / "report.json", result)
        if best_scaler is not None:
            artifacts_dir = out_dir / "artifacts"
            best_scaler.save(artifacts_dir / "scaler.json")
            save_feature_order(artifacts_dir / "features.json", dataset.feature_names)
        try:
            _save_plot(out_dir / "plot.png", best_val_equity)
        except Exception as exc:  # pragma: no cover - plotting optional
            print(f"[plot] failed: {exc}")
    return result


def aggregate_reports(folds: List[Dict]) -> Dict:
    keys = ["total_return", "max_drawdown", "sharpe", "trades", "cost_paid"]
    agg = {}
    for split in ["train", "val"]:
        metrics = {k: [] for k in keys}
        for fold in folds:
            for k in keys:
                metrics[k].append(fold[split][k])
        agg[split] = {k: float(np.mean(v)) for k, v in metrics.items()}
    return agg


def _strip_large(metrics: Dict) -> Dict:
    # Remove bulky arrays before saving
    filtered = {k: v for k, v in metrics.items() if k not in {"equity_curve", "returns"}}
    return filtered


def _save_report(path: Path, data: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=2)


def _save_equity(path: Path, equity: np.ndarray | None):
    if equity is None:
        return
    np.savetxt(path, equity, delimiter=",")


def _save_plot(path: Path, equity: np.ndarray | None):
    if equity is None:
        return
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 4))
    plt.plot(equity, label="Equity")
    plt.title("Equity Curve (best validation fold)")
    plt.xlabel("Step")
    plt.ylabel("Equity")
    plt.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _save_fold_artifacts(
    folds_dir: Path,
    fold_idx: int,
    best_w: np.ndarray,
    equity: np.ndarray,
    scaler: StandardScaler,
    input_dim: int,
) -> None:
    folds_dir.mkdir(parents=True, exist_ok=True)
    model = MLP(input_dim=input_dim)
    model.from_vector(best_w)
    np.savez(folds_dir / f"fold_{fold_idx}_best_model.npz", **model.params)
    np.savetxt(folds_dir / f"fold_{fold_idx}_equity.csv", equity, delimiter=",")
    scaler.save(folds_dir / f"fold_{fold_idx}_scaler.json")


def _save_checkpoint(
    path: Path,
    completed_folds: int,
    fold_reports: List[Dict],
    best_val: float,
    best_fold_idx: int,
    best_weights_path: str | None,
    best_val_equity_path: str | None,
    best_scaler_path: str | None,
    prev_fold_best_path: str,
) -> None:
    payload = {
        "completed_folds": completed_folds,
        "fold_reports": fold_reports,
        "best_val": best_val,
        "best_fold_idx": best_fold_idx,
        "best_weights_path": best_weights_path,
        "best_val_equity_path": best_val_equity_path,
        "best_scaler_path": best_scaler_path,
        "prev_fold_best_path": prev_fold_best_path,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2)


def _load_checkpoint(path: Path) -> Dict:
    with path.open() as f:
        return json.load(f)


def _load_weights(path: Path, input_dim: int) -> np.ndarray:
    model = MLP.load(path, input_dim=input_dim)
    return model.to_vector()
