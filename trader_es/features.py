from __future__ import annotations

import numpy as np

from .scaler import StandardScaler


def normalize_train_val(
    train_feat: np.ndarray, val_feat: np.ndarray
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Fit StandardScaler on train and apply to train/val.
    """
    scaler = StandardScaler().fit(train_feat)
    return scaler.transform(train_feat), scaler.transform(val_feat), scaler


def normalize_global(feat: np.ndarray) -> tuple[np.ndarray, StandardScaler]:
    """
    Fit StandardScaler on entire dataset (long-survival).
    """
    scaler = StandardScaler().fit(feat)
    return scaler.transform(feat), scaler
