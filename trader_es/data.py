from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from .feature_schema import build_feature_matrix, feature_names, finite_row_mask


@dataclass
class Dataset:
    df: pd.DataFrame
    features: np.ndarray
    feature_names: List[str]
    opens: np.ndarray
    closes: np.ndarray


def load_dataset(csv_path: Path, feature_cols: List[str] | None, limit_rows: int | None = None) -> Dataset:
    df = pd.read_csv(csv_path, nrows=limit_rows)
    total_rows = len(df)
    time_col = _find_time_column(df)
    if time_col is None:
        raise ValueError("Expected a timestamp column ('timestamp' or 'openTime').")
    df[time_col] = _parse_time_column(df[time_col])
    df = df.sort_values(time_col).reset_index(drop=True)

    schema_names = feature_names()
    if feature_cols is None:
        cols = schema_names
    else:
        if feature_cols != schema_names:
            raise ValueError(
                "Feature columns must match the schema order exactly. "
                f"Expected {schema_names}, got {feature_cols}"
            )
        cols = feature_cols

    if "close" not in df.columns:
        raise ValueError("Missing required column: close")
    select_cols = [time_col, "close"]
    has_open = "open" in df.columns
    if has_open:
        select_cols.append("open")
    select_cols.extend(cols)
    df = df[select_cols].copy()

    features = build_feature_matrix(df, cols)
    keep_mask = finite_row_mask(features)
    close = df["close"].to_numpy(dtype=float)
    keep_mask &= np.isfinite(close)
    keep_mask &= df[time_col].notna().to_numpy()
    if has_open:
        opens_raw = df["open"].to_numpy(dtype=float)
        keep_mask &= np.isfinite(opens_raw)

    discarded = int(len(df) - keep_mask.sum())
    if discarded:
        print(f"[data] Discarded {discarded} rows with NaN/Inf or invalid timestamps.")

    df = df.loc[keep_mask].reset_index(drop=True)
    features = features[keep_mask]
    close = close[keep_mask]
    if has_open:
        opens = opens_raw[keep_mask]
    else:
        opens = close.copy()
        if len(opens) > 1:
            opens[1:] = close[:-1]

    if len(df) == 0:
        raise ValueError("No valid rows after filtering features/metadata.")
    if len(df) < 2:
        raise ValueError("Need at least two rows after filtering.")

    print(
        f"[data] Read {total_rows} rows, kept {len(df)} after filtering. "
        f"Feature shape={features.shape} order={cols}"
    )
    return Dataset(df=df, features=features, feature_names=cols, opens=opens, closes=close)


def _find_time_column(df: pd.DataFrame) -> str | None:
    if "timestamp" in df.columns:
        return "timestamp"
    if "openTime" in df.columns:
        return "openTime"
    return None


def _parse_time_column(series: pd.Series) -> pd.Series:
    if np.issubdtype(series.dtype, np.number):
        values = series.to_numpy(dtype="int64", copy=False)
        max_val = int(np.nanmax(values)) if values.size else 0
        unit = "ms" if max_val > 10_000_000_000 else "s"
        return pd.to_datetime(values, unit=unit, errors="coerce")
    return pd.to_datetime(series, errors="coerce")


def make_walk_forward_splits(
    n_samples: int, train_days: int, val_days: int, step_days: int, freq_per_day: int = 96
) -> List[Tuple[int, int, int, int]]:
    """
    Returns list of (train_start, train_end, val_start, val_end) indices.
    """
    train_len = train_days * freq_per_day
    val_len = val_days * freq_per_day
    step = step_days * freq_per_day
    splits: List[Tuple[int, int, int, int]] = []
    start = 0
    while True:
        train_start = start
        train_end = train_start + train_len
        val_start = train_end
        val_end = val_start + val_len
        if val_end > n_samples:
            break
        splits.append((train_start, train_end, val_start, val_end))
        start += step
    return splits
