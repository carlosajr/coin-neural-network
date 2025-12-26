from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field, validator


class RunConfig(BaseModel):
    data: Path
    out: Path = Path("runs/run_001")
    seed: int = 42
    strategy: str = "walk_forward"
    fee_rate: float = 0.0001
    slippage: float = 0.0003
    train_days: int = 180
    val_days: int = 30
    step_days: int = 30
    generations: int = 100
    pop_size: int = 256
    sigma: float = 0.05
    lr: float = 0.02
    lambda_dd: float = 0.5
    mu_trades: float = 0.5
    nu_cost: float = 1.0
    start_cash: float = 1000.0
    alpha_survival: float = 2.0
    beta_profit: float = 1.0
    penalty_bust: float = 2.0
    policy_mode: str = "softmax_sample"
    temperature: float = 1.0
    cooldown_steps: int = 0
    bust_floor_pct: float = 0.10
    features: Optional[List[str]] = Field(
        default=None,
        description="Custom feature columns. Must match the feature schema order if provided.",
    )
    processes: int = 1
    warm_start: bool = True
    resume: bool = False
    init_model: Optional[Path] = None

    @validator("data")
    def data_must_exist(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(f"CSV not found: {v}")
        return v

    @validator("out")
    def ensure_out_dir(cls, v: Path) -> Path:
        v.mkdir(parents=True, exist_ok=True)
        return v

    @validator("strategy")
    def strategy_supported(cls, v: str) -> str:
        if v not in {"walk_forward", "long_survival"}:
            raise ValueError("strategy must be one of: walk_forward, long_survival")
        return v

    @validator("bust_floor_pct")
    def bust_floor_in_range(cls, v: float) -> float:
        if not (0 < v < 1):
            raise ValueError("bust_floor_pct must be between 0 and 1 (exclusive)")
        return v

    @validator("init_model")
    def init_model_must_exist(cls, v: Optional[Path]) -> Optional[Path]:
        if v is not None and not v.exists():
            raise ValueError(f"Init model not found: {v}")
        return v

    model_config = dict(arbitrary_types_allowed=True)
