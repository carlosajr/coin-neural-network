from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Iterable, List

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    dtype: str = "float"


FEATURE_SCHEMA: List[FeatureSpec] = [
    FeatureSpec("ret_1"),
    FeatureSpec("ret_5"),
    FeatureSpec("delta_sma75"),
    FeatureSpec("delta_ema13"),
    FeatureSpec("slope_sma75"),
    FeatureSpec("slope_ema13"),
    FeatureSpec("rsi"),
    FeatureSpec("delta_rsi"),
    FeatureSpec("atr_pct"),
]


def feature_names() -> List[str]:
    return [spec.name for spec in FEATURE_SCHEMA]


def validate_feature_columns(df: pd.DataFrame, names: Iterable[str]) -> None:
    missing = [name for name in names if name not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")


def build_feature_matrix(df: pd.DataFrame, names: Iterable[str]) -> np.ndarray:
    missing = [name for name in names if name not in df.columns]
    if missing:
        use_numba = os.getenv("USE_NUMBA")
        if use_numba is None:
            raise ValueError(f"Missing required feature columns: {missing}")
        from .features_fast import compute_feature_matrix, env_use_numba

        return compute_feature_matrix(
            df,
            names,
            use_numba=bool(env_use_numba()),
            validate=os.getenv("FEATURES_VALIDATE") == "1",
        )
    return df[list(names)].to_numpy(dtype=float)


def finite_row_mask(features: np.ndarray) -> np.ndarray:
    if features.size == 0:
        return np.zeros((features.shape[0],), dtype=bool)
    return np.isfinite(features).all(axis=1)
