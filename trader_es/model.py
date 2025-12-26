from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class MLP:
    input_dim: int
    hidden1: int = 64
    hidden2: int = 32
    output_dim: int = 3

    def __post_init__(self):
        self.params = self._init_params()

    def _init_params(self) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng()
        return {
            "w1": rng.normal(0, 0.05, size=(self.input_dim, self.hidden1)),
            "b1": np.zeros(self.hidden1),
            "w2": rng.normal(0, 0.05, size=(self.hidden1, self.hidden2)),
            "b2": np.zeros(self.hidden2),
            "w3": rng.normal(0, 0.05, size=(self.hidden2, self.output_dim)),
            "b3": np.zeros(self.output_dim),
        }

    def forward(self, x: np.ndarray) -> np.ndarray:
        z1 = x @ self.params["w1"] + self.params["b1"]
        a1 = np.maximum(0, z1)
        z2 = a1 @ self.params["w2"] + self.params["b2"]
        a2 = np.maximum(0, z2)
        logits = a2 @ self.params["w3"] + self.params["b3"]
        return logits

    # Flatten/unflatten helpers for ES
    def to_vector(self) -> np.ndarray:
        return np.concatenate([p.ravel() for p in self.params.values()])

    def from_vector(self, vec: np.ndarray):
        shapes = {
            "w1": (self.input_dim, self.hidden1),
            "b1": (self.hidden1,),
            "w2": (self.hidden1, self.hidden2),
            "b2": (self.hidden2,),
            "w3": (self.hidden2, self.output_dim),
            "b3": (self.output_dim,),
        }
        offset = 0
        new_params = {}
        for k, shape in shapes.items():
            size = int(np.prod(shape))
            new_params[k] = vec[offset : offset + size].reshape(shape)
            offset += size
        self.params = new_params

    def save(self, path):
        np.savez(path, **self.params)

    @classmethod
    def load(cls, path, input_dim: int) -> "MLP":
        data = np.load(path)
        model = cls(input_dim=input_dim)
        model.params = {k: data[k] for k in data.files}
        return model


@dataclass
class LongSurvivalModel:
    input_dim: int
    hidden1: int = 64
    hidden2: int = 32

    def __post_init__(self):
        self.params = self._init_params()

    def _init_params(self) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng()
        return {
            "w1": rng.normal(0, 0.05, size=(self.input_dim, self.hidden1)),
            "b1": np.zeros(self.hidden1),
            "w2": rng.normal(0, 0.05, size=(self.hidden1, self.hidden2)),
            "b2": np.zeros(self.hidden2),
            "w_flat": rng.normal(0, 0.05, size=(self.hidden2, 2)),
            "b_flat": np.array([0.0, 1.0]),  # bias to HOLD
            "w_long": rng.normal(0, 0.05, size=(self.hidden2, 2)),
            "b_long": np.array([0.0, 1.0]),  # bias to HOLD
        }

    def _trunk(self, x: np.ndarray) -> np.ndarray:
        z1 = x @ self.params["w1"] + self.params["b1"]
        a1 = np.maximum(0, z1)
        z2 = a1 @ self.params["w2"] + self.params["b2"]
        a2 = np.maximum(0, z2)
        return a2

    def forward_logits(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        hidden = self._trunk(x)
        flat_logits = hidden @ self.params["w_flat"] + self.params["b_flat"]
        long_logits = hidden @ self.params["w_long"] + self.params["b_long"]
        return flat_logits, long_logits

    def select_action(
        self,
        feature_t: np.ndarray,
        state: int,
        policy_mode: str = "argmax",
        temperature: float = 1.0,
        rng: np.random.Generator | None = None,
    ) -> int:
        """
        Returns 0=BUY/SELL (state-dependent) or 1=HOLD.
        Supports stochastic sampling when policy_mode='softmax_sample'.
        """
        flat_logits, long_logits = self.forward_logits(feature_t[None, :])
        logits = flat_logits[0] if state == 0 else long_logits[0]
        if policy_mode == "softmax_sample":
            if rng is None:
                rng = np.random.default_rng()
            temp = max(1e-6, float(temperature))
            scaled = logits / temp
            scaled = scaled - np.max(scaled)  # stabilize
            exps = np.exp(scaled)
            denom = np.sum(exps)
            if not np.isfinite(denom) or denom <= 0:
                probs = np.ones_like(exps) / len(exps)
            else:
                probs = exps / denom
            if np.any(~np.isfinite(probs)) or probs.sum() <= 0:
                probs = np.ones_like(exps) / len(exps)
            return int(rng.choice(len(probs), p=probs))
        return int(np.argmax(logits))

    def to_vector(self) -> np.ndarray:
        return np.concatenate([p.ravel() for p in self.params.values()])

    def from_vector(self, vec: np.ndarray):
        shapes = {
            "w1": (self.input_dim, self.hidden1),
            "b1": (self.hidden1,),
            "w2": (self.hidden1, self.hidden2),
            "b2": (self.hidden2,),
            "w_flat": (self.hidden2, 2),
            "b_flat": (2,),
            "w_long": (self.hidden2, 2),
            "b_long": (2,),
        }
        offset = 0
        new_params = {}
        for k, shape in shapes.items():
            size = int(np.prod(shape))
            new_params[k] = vec[offset : offset + size].reshape(shape)
            offset += size
        self.params = new_params

    def save(self, path):
        np.savez(path, **self.params)

    @classmethod
    def load(cls, path, input_dim: int) -> "LongSurvivalModel":
        data = np.load(path)
        model = cls(input_dim=input_dim)
        model.params = {k: data[k] for k in data.files}
        return model
