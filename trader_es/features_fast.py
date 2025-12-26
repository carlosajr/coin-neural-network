from __future__ import annotations

import logging
import os
from typing import Dict, Iterable

import numpy as np

try:  # Optional dependency
    from numba import njit

    NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - optional path
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):  # type: ignore[misc]
        def _wrap(fn):
            return fn

        return _wrap

LOGGER = logging.getLogger(__name__)

DEFAULT_SMA_WINDOW = 75
DEFAULT_EMA_SPAN = 13
DEFAULT_SLOPE_LAG = 5
DEFAULT_RSI_PERIOD = 14
DEFAULT_ATR_PERIOD = 14


def _as_float_array(values: np.ndarray | Iterable[float]) -> np.ndarray:
    if hasattr(values, "to_numpy"):
        return values.to_numpy(dtype=np.float64, copy=False)  # type: ignore[no-any-return]
    return np.asarray(values, dtype=np.float64)


def _log_returns_numpy(close: np.ndarray, period: int) -> np.ndarray:
    n = close.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if period <= 0 or n == 0:
        return out
    for i in range(period, n):
        prev = close[i - period]
        curr = close[i]
        if prev > 0.0 and curr > 0.0:
            out[i] = np.log(curr / prev)
    return out


def _sma_numpy(close: np.ndarray, window: int) -> np.ndarray:
    n = close.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if window <= 0 or n == 0:
        return out
    acc = 0.0
    for i in range(n):
        acc += close[i]
        if i >= window:
            acc -= close[i - window]
        if i >= window - 1:
            out[i] = acc / window
    return out


def _ema_numpy(close: np.ndarray, span: int) -> np.ndarray:
    n = close.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or span <= 0:
        return out
    alpha = 2.0 / (span + 1.0)
    out[0] = close[0]
    for i in range(1, n):
        out[i] = alpha * close[i] + (1.0 - alpha) * out[i - 1]
    return out


def _rsi_wilder_numpy(close: np.ndarray, period: int) -> np.ndarray:
    n = close.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= period or period <= 0:
        return out
    gains = 0.0
    losses = 0.0
    for i in range(1, period + 1):
        delta = close[i] - close[i - 1]
        if delta > 0:
            gains += delta
        else:
            losses -= delta
    avg_gain = gains / period
    avg_loss = losses / period
    if avg_loss == 0.0:
        out[period] = 100.0
    else:
        rs = avg_gain / avg_loss
        out[period] = 100.0 - (100.0 / (1.0 + rs))
    for i in range(period + 1, n):
        delta = close[i] - close[i - 1]
        gain = delta if delta > 0.0 else 0.0
        loss = -delta if delta < 0.0 else 0.0
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
        if avg_loss == 0.0:
            out[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            out[i] = 100.0 - (100.0 / (1.0 + rs))
    return out


def _atr_pct_numpy(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    n = close.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or period <= 0:
        return out
    tr = np.empty(n, dtype=np.float64)
    for i in range(n):
        if i == 0:
            tr[i] = high[i] - low[i]
        else:
            h_l = high[i] - low[i]
            h_pc = abs(high[i] - close[i - 1])
            l_pc = abs(low[i] - close[i - 1])
            tr[i] = max(h_l, h_pc, l_pc)
    if n < period:
        return out
    acc = 0.0
    for i in range(period):
        acc += tr[i]
    atr = acc / period
    if close[period - 1] != 0.0:
        out[period - 1] = atr / close[period - 1]
    for i in range(period, n):
        atr = (atr * (period - 1) + tr[i]) / period
        if close[i] != 0.0:
            out[i] = atr / close[i]
    return out


@njit(cache=True, fastmath=True)
def _log_returns_numba(close: np.ndarray, period: int) -> np.ndarray:
    n = close.shape[0]
    out = np.empty(n, dtype=np.float64)
    out[:] = np.nan
    if period <= 0 or n == 0:
        return out
    for i in range(period, n):
        prev = close[i - period]
        curr = close[i]
        if prev > 0.0 and curr > 0.0:
            out[i] = np.log(curr / prev)
    return out


@njit(cache=True, fastmath=True)
def _sma_numba(close: np.ndarray, window: int) -> np.ndarray:
    n = close.shape[0]
    out = np.empty(n, dtype=np.float64)
    out[:] = np.nan
    if window <= 0 or n == 0:
        return out
    acc = 0.0
    for i in range(n):
        acc += close[i]
        if i >= window:
            acc -= close[i - window]
        if i >= window - 1:
            out[i] = acc / window
    return out


@njit(cache=True, fastmath=True)
def _ema_numba(close: np.ndarray, span: int) -> np.ndarray:
    n = close.shape[0]
    out = np.empty(n, dtype=np.float64)
    out[:] = np.nan
    if n == 0 or span <= 0:
        return out
    alpha = 2.0 / (span + 1.0)
    out[0] = close[0]
    for i in range(1, n):
        out[i] = alpha * close[i] + (1.0 - alpha) * out[i - 1]
    return out


@njit(cache=True, fastmath=True)
def _rsi_wilder_numba(close: np.ndarray, period: int) -> np.ndarray:
    n = close.shape[0]
    out = np.empty(n, dtype=np.float64)
    out[:] = np.nan
    if n <= period or period <= 0:
        return out
    gains = 0.0
    losses = 0.0
    for i in range(1, period + 1):
        delta = close[i] - close[i - 1]
        if delta > 0.0:
            gains += delta
        else:
            losses -= delta
    avg_gain = gains / period
    avg_loss = losses / period
    if avg_loss == 0.0:
        out[period] = 100.0
    else:
        rs = avg_gain / avg_loss
        out[period] = 100.0 - (100.0 / (1.0 + rs))
    for i in range(period + 1, n):
        delta = close[i] - close[i - 1]
        gain = delta if delta > 0.0 else 0.0
        loss = -delta if delta < 0.0 else 0.0
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
        if avg_loss == 0.0:
            out[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            out[i] = 100.0 - (100.0 / (1.0 + rs))
    return out


@njit(cache=True, fastmath=True)
def _atr_pct_numba(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    n = close.shape[0]
    out = np.empty(n, dtype=np.float64)
    out[:] = np.nan
    if n == 0 or period <= 0:
        return out
    tr = np.empty(n, dtype=np.float64)
    for i in range(n):
        if i == 0:
            tr[i] = high[i] - low[i]
        else:
            h_l = high[i] - low[i]
            h_pc = abs(high[i] - close[i - 1])
            l_pc = abs(low[i] - close[i - 1])
            tr[i] = max(h_l, h_pc, l_pc)
    if n < period:
        return out
    acc = 0.0
    for i in range(period):
        acc += tr[i]
    atr = acc / period
    if close[period - 1] != 0.0:
        out[period - 1] = atr / close[period - 1]
    for i in range(period, n):
        atr = (atr * (period - 1) + tr[i]) / period
        if close[i] != 0.0:
            out[i] = atr / close[i]
    return out


def compute_features_numpy(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    sma_window: int = DEFAULT_SMA_WINDOW,
    ema_span: int = DEFAULT_EMA_SPAN,
    slope_lag: int = DEFAULT_SLOPE_LAG,
    rsi_period: int = DEFAULT_RSI_PERIOD,
    atr_period: int = DEFAULT_ATR_PERIOD,
) -> Dict[str, np.ndarray]:
    close = _as_float_array(close)
    high = _as_float_array(high)
    low = _as_float_array(low)
    ret_1 = _log_returns_numpy(close, 1)
    ret_5 = _log_returns_numpy(close, 5)
    sma = _sma_numpy(close, sma_window)
    ema = _ema_numpy(close, ema_span)
    rsi = _rsi_wilder_numpy(close, rsi_period)
    atr_pct = _atr_pct_numpy(high, low, close, atr_period)

    delta_sma = (close - sma) / sma
    delta_ema = (close - ema) / ema

    slope_sma = np.full_like(sma, np.nan)
    slope_ema = np.full_like(ema, np.nan)
    if slope_lag > 0:
        slope_sma[slope_lag:] = (sma[slope_lag:] - sma[:-slope_lag]) / sma[:-slope_lag]
        slope_ema[slope_lag:] = (ema[slope_lag:] - ema[:-slope_lag]) / ema[:-slope_lag]

    delta_rsi = np.full_like(rsi, np.nan)
    delta_rsi[1:] = rsi[1:] - rsi[:-1]

    return {
        "ret_1": ret_1,
        "ret_5": ret_5,
        "delta_sma75": delta_sma,
        "delta_ema13": delta_ema,
        "slope_sma75": slope_sma,
        "slope_ema13": slope_ema,
        "rsi": rsi,
        "delta_rsi": delta_rsi,
        "atr_pct": atr_pct,
    }


def compute_features_numba(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    sma_window: int = DEFAULT_SMA_WINDOW,
    ema_span: int = DEFAULT_EMA_SPAN,
    slope_lag: int = DEFAULT_SLOPE_LAG,
    rsi_period: int = DEFAULT_RSI_PERIOD,
    atr_period: int = DEFAULT_ATR_PERIOD,
) -> Dict[str, np.ndarray]:
    if not NUMBA_AVAILABLE:
        raise RuntimeError("Numba is not available. Install with: pip install numba")
    close = _as_float_array(close)
    high = _as_float_array(high)
    low = _as_float_array(low)
    ret_1 = _log_returns_numba(close, 1)
    ret_5 = _log_returns_numba(close, 5)
    sma = _sma_numba(close, sma_window)
    ema = _ema_numba(close, ema_span)
    rsi = _rsi_wilder_numba(close, rsi_period)
    atr_pct = _atr_pct_numba(high, low, close, atr_period)

    delta_sma = (close - sma) / sma
    delta_ema = (close - ema) / ema

    slope_sma = np.full_like(sma, np.nan)
    slope_ema = np.full_like(ema, np.nan)
    if slope_lag > 0:
        slope_sma[slope_lag:] = (sma[slope_lag:] - sma[:-slope_lag]) / sma[:-slope_lag]
        slope_ema[slope_lag:] = (ema[slope_lag:] - ema[:-slope_lag]) / ema[:-slope_lag]

    delta_rsi = np.full_like(rsi, np.nan)
    delta_rsi[1:] = rsi[1:] - rsi[:-1]

    return {
        "ret_1": ret_1,
        "ret_5": ret_5,
        "delta_sma75": delta_sma,
        "delta_ema13": delta_ema,
        "slope_sma75": slope_sma,
        "slope_ema13": slope_ema,
        "rsi": rsi,
        "delta_rsi": delta_rsi,
        "atr_pct": atr_pct,
    }


def compute_feature_matrix(
    df,
    names: Iterable[str],
    use_numba: bool,
    validate: bool = False,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> np.ndarray:
    if "close" not in df.columns:
        raise ValueError("Missing required column: close")
    if "high" not in df.columns or "low" not in df.columns:
        raise ValueError("Missing required columns: high/low (needed for atr_pct)")

    close = _as_float_array(df["close"])
    high = _as_float_array(df["high"])
    low = _as_float_array(df["low"])

    if use_numba:
        features = compute_features_numba(close, high, low)
        if validate:
            base = compute_features_numpy(close, high, low)
            _validate_equivalence(base, features, rtol=rtol, atol=atol)
    else:
        features = compute_features_numpy(close, high, low)

    return np.column_stack([features[name] for name in names]).astype(np.float64, copy=False)


def _validate_equivalence(
    baseline: Dict[str, np.ndarray],
    accelerated: Dict[str, np.ndarray],
    rtol: float,
    atol: float,
) -> None:
    mismatches = []
    for name, base_arr in baseline.items():
        fast_arr = accelerated.get(name)
        if fast_arr is None:
            mismatches.append(name)
            continue
        if not np.allclose(base_arr, fast_arr, rtol=rtol, atol=atol, equal_nan=True):
            diff = np.nanmax(np.abs(base_arr - fast_arr))
            mismatches.append(f"{name} (max diff {diff:.3e})")
    if mismatches:
        LOGGER.warning("Numba feature mismatch: %s", ", ".join(mismatches))


def env_use_numba() -> bool | None:
    raw = os.getenv("USE_NUMBA")
    if raw is None:
        return None
    return raw.strip().lower() in {"1", "true", "yes", "on"}
