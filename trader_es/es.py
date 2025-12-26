from __future__ import annotations

import csv
import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Tuple

import numpy as np

from .env import run_policy
from .env_long_survival import evaluate_long_survival_model
from .model import MLP
from .model import LongSurvivalModel


def fitness_fn(metrics: dict, lambda_dd: float, mu_trades: float, nu_cost: float) -> float:
    total_return = metrics["total_return"]
    max_dd = abs(metrics["max_drawdown"])
    trades = metrics["trades"]
    cost_paid = metrics["cost_paid"]
    n = len(metrics["returns"])
    trade_penalty = mu_trades * (trades / max(1, n))
    return float(np.log1p(total_return) - lambda_dd * max_dd - trade_penalty - nu_cost * cost_paid)


@dataclass
class ESTrainer:
    base_model: MLP
    sigma: float
    lr: float
    pop_size: int
    lambda_dd: float
    mu_trades: float
    nu_cost: float
    fee_rate: float
    slippage: float
    processes: int = 1
    seed: int = 42

    def train(
        self, features: np.ndarray, opens: np.ndarray, closes: np.ndarray, generations: int
    ) -> Tuple[np.ndarray, float]:
        rng = np.random.default_rng(self.seed)
        weights = self.base_model.to_vector()
        best_w = weights.copy()
        best_fit = -np.inf

        eval_args = (features, opens, closes)

        for gen in range(generations):
            noises = rng.normal(size=(self.pop_size, weights.size))
            rewards = np.zeros(self.pop_size, dtype=float)

            if self.processes > 1:
                with mp.Pool(processes=self.processes) as pool:
                    results = pool.starmap(
                        _eval_candidate,
                        [
                            (
                                weights + self.sigma * noises[i],
                                eval_args,
                                self._fitness_params(),
                            )
                            for i in range(self.pop_size)
                        ],
                    )
                rewards = np.array(results)
            else:
                for i in range(self.pop_size):
                    rewards[i] = _eval_candidate(weights + self.sigma * noises[i], eval_args, self._fitness_params())

            norm_r = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
            grad = (norm_r[:, None] * noises).mean(axis=0) / self.sigma
            weights = weights + self.lr * grad

            gen_best = rewards.max()
            if gen_best > best_fit:
                best_idx = int(rewards.argmax())
                best_w = (weights + self.sigma * noises[best_idx]).copy()
                best_fit = gen_best

            if gen % max(1, generations // 10) == 0 or gen == generations - 1:
                print(f"[ES] gen {gen+1}/{generations} reward_mean={rewards.mean():.4f} best={best_fit:.4f}")

        return best_w, best_fit

    def _fitness_params(self):
        return (self.lambda_dd, self.mu_trades, self.nu_cost, self.fee_rate, self.slippage, self.base_model.input_dim)


def _eval_candidate(weights: np.ndarray, eval_args, params) -> float:
    lambda_dd, mu_trades, nu_cost, fee_rate, slippage, input_dim = params
    features, opens, closes = eval_args
    model = MLP(input_dim=input_dim)
    model.from_vector(weights)
    metrics, _ = run_policy(model, features, opens, closes, fee_rate, slippage)
    return fitness_fn(metrics, lambda_dd, mu_trades, nu_cost)


@dataclass
class ESLongSurvivalTrainer:
    base_model: LongSurvivalModel
    sigma: float
    lr: float
    pop_size: int
    alpha_survival: float
    beta_profit: float
    mu_trades: float
    nu_cost: float
    penalty_bust: float
    fee_rate: float
    slippage: float
    start_cash: float
    processes: int = 1
    seed: int = 42
    out_dir: Path | None = None
    open_times: np.ndarray | None = None
    policy_mode: str = "softmax_sample"
    temperature: float = 1.0
    cooldown_steps: int = 0
    bust_floor_pct: float = 0.10

    def train(
        self, features: np.ndarray, opens: np.ndarray, closes: np.ndarray, generations: int
    ) -> Tuple[np.ndarray, float, dict]:
        rng = np.random.default_rng(self.seed)
        weights = self.base_model.to_vector()
        best_w = weights.copy()
        best_fit = -np.inf
        best_metrics = {}

        eval_args = (features, opens, closes)
        total_steps = max(1, len(opens) - 1)
        progress_path = None
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            progress_path = self.out_dir / "progress.csv"
            if not progress_path.exists():
                with progress_path.open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        [
                            "gen",
                            "raw_mean",
                            "raw_std",
                            "best_fit",
                            "bust_count",
                            "bust_min",
                            "bust_med",
                            "bust_p95",
                            "survivors_count",
                            "surv_mean_usdt",
                            "surv_max_usdt",
                            "best_final_usdt",
                            "best_steps",
                            "best_trades",
                            "best_cost",
                        ]
                    )

        for gen in range(generations):
            print(f"[ES-LS] gen {gen+1}/{generations} started")
            noises = rng.normal(size=(self.pop_size, weights.size))
            rewards = np.zeros(self.pop_size, dtype=float)
            metrics_list = [None] * self.pop_size

            if self.processes > 1:
                with mp.Pool(processes=self.processes) as pool:
                    results = pool.starmap(
                        _eval_candidate_long,
                        [
                            (
                                weights + self.sigma * noises[i],
                                eval_args,
                                self._fitness_params(gen, i),
                            )
                            for i in range(self.pop_size)
                        ],
                    )
                for i, (fit, m) in enumerate(results):
                    rewards[i] = fit
                    metrics_list[i] = m
            else:
                for i in range(self.pop_size):
                    rewards[i], metrics_list[i] = _eval_candidate_long(
                        weights + self.sigma * noises[i], eval_args, self._fitness_params(gen, i)
                    )

            reward_mean = rewards.mean()
            reward_std = rewards.std()
            if reward_std < 1e-12:
                reward_std = 1e-6
                trades_mean = np.mean([m.get("trades", 0) for m in metrics_list])
                buys_mean = np.mean([m.get("action_counts", {}).get("buy", 0) for m in metrics_list])
                sells_mean = np.mean([m.get("action_counts", {}).get("sell", 0) for m in metrics_list])
                holds_mean = np.mean([m.get("action_counts", {}).get("hold", 0) for m in metrics_list])
                buy_std = np.std([m.get("action_counts", {}).get("buy", 0) for m in metrics_list])
                hold_std = np.std([m.get("action_counts", {}).get("hold", 0) for m in metrics_list])
                print(
                    "[ES-LS] degenerate rewards (std ~ 0); using epsilon normalization. "
                    f"trades_mean={trades_mean:.2f} buys_mean={buys_mean:.2f} "
                    f"sells_mean={sells_mean:.2f} holds_mean={holds_mean:.2f} "
                    f"std_buy={buy_std:.2f} std_hold={hold_std:.2f}"
                )
            else:
                trades_mean = np.mean([m.get("trades", 0) for m in metrics_list])
                buys_mean = np.mean([m.get("action_counts", {}).get("buy", 0) for m in metrics_list])
                sells_mean = np.mean([m.get("action_counts", {}).get("sell", 0) for m in metrics_list])
                holds_mean = np.mean([m.get("action_counts", {}).get("hold", 0) for m in metrics_list])
                buy_std = np.std([m.get("action_counts", {}).get("buy", 0) for m in metrics_list])
                hold_std = np.std([m.get("action_counts", {}).get("hold", 0) for m in metrics_list])
            norm_r = (rewards - reward_mean) / (reward_std + 1e-8)
            grad = (norm_r[:, None] * noises).mean(axis=0) / self.sigma
            weights = weights + self.lr * grad

            gen_best_idx = int(rewards.argmax())
            gen_best = rewards[gen_best_idx]
            gen_best_metrics = metrics_list[gen_best_idx]
            if gen_best > best_fit:
                best_w = (weights + self.sigma * noises[gen_best_idx]).copy()
                best_fit = gen_best
                best_metrics = gen_best_metrics

            busted_mask = np.array([m.get("busted", False) for m in metrics_list], dtype=bool)
            steps_arr = np.array([m.get("steps_survived", 0) for m in metrics_list], dtype=float)
            final_arr = np.array([m.get("final_usdt", 0.0) for m in metrics_list], dtype=float)
            trades_arr = np.array([m.get("trades", 0) for m in metrics_list], dtype=float)
            cost_arr = np.array([m.get("cost_paid", 0.0) for m in metrics_list], dtype=float)
            bust_steps = np.array(
                [
                    np.nan if m.get("bust_step") is None else float(m.get("bust_step"))
                    for m in metrics_list
                ]
            )

            bust_count = int(busted_mask.sum())
            bust_min = float(np.nanmin(bust_steps)) if bust_count > 0 else np.nan
            bust_med = float(np.nanmedian(bust_steps)) if bust_count > 0 else np.nan
            bust_p95 = float(np.nanpercentile(bust_steps, 95)) if bust_count > 0 else np.nan
            survivors_mask = steps_arr == total_steps
            survivors_count = int(survivors_mask.sum())
            surv_mean_usdt = float(final_arr[survivors_mask].mean()) if survivors_count > 0 else 0.0
            surv_max_usdt = float(final_arr[survivors_mask].max()) if survivors_count > 0 else 0.0

            print(
                "[ES-LS] gen {}/{} raw_mean={:.4f} raw_std={:.4f} best={:.4f}".format(
                    gen + 1, generations, reward_mean, reward_std, gen_best
                )
            )
            print(
                "        bust={}/{} bust_step[min/med/p95]={}/{}/{} survivors={}/{} "
                "surv_usdt[mean/max]={:.4f}/{:.4f} holds_mean={:.2f} pct_holds={:.2f} "
                "std_buy={:.2f} std_hold={:.2f}".format(
                    bust_count,
                    self.pop_size,
                    "nan" if np.isnan(bust_min) else int(bust_min),
                    "nan" if np.isnan(bust_med) else int(bust_med),
                    "nan" if np.isnan(bust_p95) else int(bust_p95),
                    survivors_count,
                    self.pop_size,
                    surv_mean_usdt,
                    surv_max_usdt,
                    holds_mean,
                    holds_mean / max(1.0, holds_mean + buys_mean + sells_mean),
                    buy_std,
                    hold_std,
                )
            )
            print(
                "        best_usdt={:.4f} best_steps={} best_trades={} best_cost={:.4f}".format(
                    gen_best_metrics.get("final_usdt"),
                    gen_best_metrics.get("steps_survived"),
                    gen_best_metrics.get("trades"),
                    gen_best_metrics.get("cost_paid"),
                )
            )

            if bust_count > 0:
                pairs = []
                for m in metrics_list:
                    if m.get("busted"):
                        pairs.append(
                            (
                                m.get("bust_step"),
                                m.get("final_usdt"),
                                m.get("bust_iso") or m.get("bust_open_time"),
                            )
                        )
                pairs = [p for p in pairs if p[0] is not None]
                pairs.sort(key=lambda x: (x[0], x[1]))
                earliest = pairs[:5]
                if earliest:
                    print(f"        earliest_busts={earliest}")

            if progress_path is not None:
                with progress_path.open("a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        [
                            gen + 1,
                            reward_mean,
                            reward_std,
                            gen_best,
                            bust_count,
                            "" if np.isnan(bust_min) else int(bust_min),
                            "" if np.isnan(bust_med) else int(bust_med),
                            "" if np.isnan(bust_p95) else int(bust_p95),
                            survivors_count,
                            surv_mean_usdt,
                            surv_max_usdt,
                            gen_best_metrics.get("final_usdt"),
                            gen_best_metrics.get("steps_survived"),
                            gen_best_metrics.get("trades"),
                            gen_best_metrics.get("cost_paid"),
                        ]
                    )

        return best_w, best_fit, best_metrics

    def _fitness_params(self, gen: int, idx: int):
        return (
            self.alpha_survival,
            self.beta_profit,
            self.mu_trades,
            self.nu_cost,
            self.penalty_bust,
            self.fee_rate,
            self.slippage,
            self.start_cash,
            self.base_model.input_dim,
            self.open_times,
            self.policy_mode,
            self.temperature,
            self.cooldown_steps,
            self.seed + gen * 10000 + idx,
            self.bust_floor_pct,
        )


def _eval_candidate_long(weights: np.ndarray, eval_args, params) -> Tuple[float, dict]:
    (
        alpha_survival,
        beta_profit,
        mu_trades,
        nu_cost,
        penalty_bust,
        fee_rate,
        slippage,
        start_cash,
        input_dim,
        open_times,
        policy_mode,
        temperature,
        cooldown_steps,
        sample_seed,
        bust_floor_pct,
    ) = params
    features, opens, closes = eval_args
    model = LongSurvivalModel(input_dim=input_dim)
    model.from_vector(weights)
    return evaluate_long_survival_model(
        model,
        features,
        opens,
        closes,
        start_cash,
        fee_rate,
        slippage,
        alpha_survival,
        beta_profit,
        mu_trades,
        nu_cost,
        penalty_bust,
        open_times,
        policy_mode=policy_mode,
        temperature=temperature,
        sample_seed=sample_seed,
        cooldown_steps=cooldown_steps,
        bust_floor_pct=bust_floor_pct,
    )
