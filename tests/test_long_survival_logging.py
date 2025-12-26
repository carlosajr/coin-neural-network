import numpy as np
import pandas as pd

from trader_es.config import RunConfig
from trader_es.data import Dataset
from trader_es.long_survival import run_long_survival


def test_progress_csv_created(tmp_path):
    n = 50
    opens = np.linspace(10.0, 11.0, n)
    closes = opens + 0.1
    features = np.zeros((n, 1))
    df = pd.DataFrame(
        {
            "openTime": pd.date_range("2020-01-01", periods=n, freq="15min"),
            "open": opens,
            "close": closes,
        }
    )
    dataset = Dataset(df=df, features=features, feature_names=["f1"], opens=opens, closes=closes)

    data_path = tmp_path / "dummy.csv"
    data_path.write_text("dummy")
    out_dir = tmp_path / "out"
    cfg = RunConfig(
        data=data_path,
        out=out_dir,
        strategy="long_survival",
        generations=2,
        pop_size=8,
        sigma=0.01,
        lr=0.001,
        mu_trades=0.0,
        nu_cost=0.0,
    )

    run_long_survival(dataset, cfg)
    progress_path = out_dir / "progress.csv"
    assert progress_path.exists()
    lines = progress_path.read_text().strip().splitlines()
    assert len(lines) >= 3  # header + 2 generations
