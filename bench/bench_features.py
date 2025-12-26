#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from trader_es.feature_schema import feature_names
from trader_es.features_fast import compute_feature_matrix


def _bench(fn, repeats: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    best = None
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - start
        if best is None or elapsed < best:
            best = elapsed
    return float(best or 0.0)


def main() -> None:
    data_path = Path(os.getenv("BENCH_DATA", "BTCUSDT-15m-all-enriched.csv"))
    rows = int(os.getenv("BENCH_ROWS", "200000"))
    repeats = int(os.getenv("BENCH_REPEATS", "5"))
    warmup = int(os.getenv("BENCH_WARMUP", "1"))

    df = pd.read_csv(data_path, nrows=rows, usecols=["openTime", "high", "low", "close"])
    names = feature_names()

    def run_numpy():
        compute_feature_matrix(df, names, use_numba=False)

    def run_numba():
        compute_feature_matrix(df, names, use_numba=True, validate=False)

    t_numpy = _bench(run_numpy, repeats=repeats, warmup=warmup)
    t_numba = _bench(run_numba, repeats=repeats, warmup=warmup)

    print(f"rows={len(df)} repeats={repeats} warmup={warmup}")
    print(f"numpy_best_sec={t_numpy:.6f}")
    print(f"numba_best_sec={t_numba:.6f}")
    if t_numba > 0:
        print(f"speedup={t_numpy / t_numba:.2f}x")

    results = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "rows": len(df),
        "repeats": repeats,
        "warmup": warmup,
        "numpy_best_sec": t_numpy,
        "numba_best_sec": t_numba,
    }

    out_path = Path("bench/results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
