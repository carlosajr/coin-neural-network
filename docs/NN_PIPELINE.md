# Current NN Pipeline (as-is)

This document describes how the pipeline works **before** the enriched CSV feature update.

## Dataset loading
- Entry point: `trader_es.data.load_dataset`.
- Reads CSV with `pandas.read_csv`.
- If `openTime` exists, parses it as ms timestamp (`pd.to_datetime(..., unit="ms")`).
- Sorts by `openTime` ascending and resets index.
- Adds log returns via `trader_es.features.add_log_returns`:
  - Creates `log_return_{1,4,16}` from `close`.
- Selects features via `trader_es.features.select_features`:
  - Defaults to `DEFAULT_FEATURES` list from `trader_es/features.py`, filtered to columns that exist.
  - If `--features` is passed, uses those columns and errors if any are missing.
- Produces:
  - `Dataset.features` = raw feature matrix (no scaling at load time).
  - `Dataset.opens` = `open` column array.
  - `Dataset.closes` = `close` column array.

## Feature selection / schema
- Central list: `DEFAULT_FEATURES` in `trader_es/features.py`.
- Includes log returns + indicators (EMA/SMA/MACD/RSI/BB/ATR/ADX/OBV/MFI).
- No explicit schema validation beyond missing column check when `--features` is supplied.

## Normalization / scaling
- Walk-forward:
  - `trader_es.features.normalize_train_val` computes mean/std on train.
  - Applies `(x-mean)/std` to train and val.
- Long-survival:
  - `trader_es.features.normalize_global` computes mean/std on entire dataset.
- Mean/std are stored in JSON report for reference but no standalone scaler artifact.

## Windowing / lookback
- No explicit windowing in the model.
- Each candle is a single feature vector (shape `(N, features)`).

## Labels / targets
- There are no explicit labels or supervised targets.
- The Evolution Strategies trainer optimizes a trading policy using backtest reward.

## Training
- CLI entry: `trader_es.run` (console script `trader-es`).
- Walk-forward strategy:
  - `trader_es.walk_forward.run_walk_forward` uses splits from `make_walk_forward_splits`.
  - Trains ES on train split, validates on val split.
  - Picks best validation fold and saves model.
- Long-survival strategy:
  - `trader_es.long_survival.run_long_survival` trains on entire dataset.

## Model
- `trader_es.model.MLP` (and `LongSurvivalModel`) are pure numpy MLPs.
- `input_dim` is inferred from feature matrix width.

## Saving
- Walk-forward:
  - `best_model.npz` saved to `--out`.
  - `report.json`, `equity_curve.csv`, `plot.png`.
- Long-survival:
  - Same artifacts, plus mean/std in report.

## Inference / backtest
- Backtest used internally:
  - `trader_es.env.run_policy` calls `model.forward(features)`.
  - Uses argmax actions and simulates T+1 execution.
- No standalone inference script or scaler persistence.
