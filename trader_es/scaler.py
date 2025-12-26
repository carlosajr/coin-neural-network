from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class StandardScaler:
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    eps: float = 1e-8

    def fit(self, x: np.ndarray) -> "StandardScaler":
        if x.size == 0:
            raise ValueError("Cannot fit scaler on empty array.")
        self.mean = x.mean(axis=0)
        self.std = x.std(axis=0) + self.eps
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise ValueError("Scaler is not fitted.")
        return (x - self.mean) / self.std

    def to_dict(self) -> dict:
        if self.mean is None or self.std is None:
            raise ValueError("Scaler is not fitted.")
        return {
            "type": "standard",
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "eps": float(self.eps),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "StandardScaler":
        scaler = cls(eps=float(payload.get("eps", 1e-8)))
        scaler.mean = np.asarray(payload["mean"], dtype=float)
        scaler.std = np.asarray(payload["std"], dtype=float)
        return scaler

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "StandardScaler":
        with path.open() as f:
            payload = json.load(f)
        return cls.from_dict(payload)
