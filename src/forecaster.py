"""
PM2.5 time-series forecasting using SARIMA.

Model specification selected from literature:
  SARIMA(p=1, d=1, q=1)(P=1, D=1, Q=1, s=24)
  → captures hourly autocorrelation + 24-hour seasonality

If statsmodels SARIMAX fails (convergence / memory), falls back to a
simple seasonal naive + drift forecaster as a robust baseline.
"""

import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")


def test_stationarity(series: pd.Series) -> dict:
    """Augmented Dickey-Fuller test for stationarity."""
    result = adfuller(series.dropna(), autolag="AIC")
    return {
        "adf_statistic": float(result[0]),
        "p_value":       float(result[1]),
        "is_stationary": result[1] < 0.05,
        "critical_values": result[4],
    }


def fit_sarima(
    series: pd.Series,
    order: tuple = (1, 1, 1),
    seasonal_order: tuple = (1, 1, 1, 24),
) -> object:
    """Fit SARIMA on the provided series (daily averages recommended)."""
    model = SARIMAX(
        series,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(disp=False, maxiter=200)
    return result


def seasonal_naive_forecast(series: pd.Series, steps: int, period: int = 24) -> np.ndarray:
    """
    Seasonal naïve forecast: ŷ_{t+h} = y_{t+h-period} + drift
    where drift = (last_val - series[-(period+1)]) / period
    """
    vals = series.values
    last_season = vals[-period:]
    base = np.tile(last_season, (steps // period) + 1)[:steps]
    # linear drift correction
    if len(vals) > period:
        drift = (vals[-1] - vals[-period - 1]) / period
        drift_arr = np.arange(1, steps + 1) * drift
        base = base + drift_arr
    return np.clip(base, 0.5, None)


def forecast(
    series: pd.Series,
    steps: int = 72,          # 72 hours ahead (3 days)
    use_daily: bool = True,   # aggregate to daily before fitting (faster)
) -> pd.DataFrame:
    """
    Forecast PM2.5 `steps` periods ahead.
    Returns DataFrame with columns: [forecast, lower_ci, upper_ci].
    """
    if use_daily:
        fit_series = series.resample("D").mean().dropna()
        s_order    = (1, 1, 1, 7)    # weekly seasonality for daily data
        n_steps    = max(1, steps // 24)
        freq_label = "D"
    else:
        fit_series = series.dropna()
        s_order    = (1, 1, 1, 24)
        n_steps    = steps
        freq_label = "h"

    last_date = fit_series.index[-1]

    try:
        result = fit_sarima(fit_series, seasonal_order=s_order)
        pred   = result.get_forecast(steps=n_steps)
        fc     = pred.predicted_mean
        ci     = pred.conf_int(alpha=0.10)  # 90% CI

        future_idx = pd.date_range(last_date, periods=n_steps + 1, freq=freq_label)[1:]
        out = pd.DataFrame(
            {
                "forecast":  fc.values,
                "lower_ci":  ci.iloc[:, 0].values,
                "upper_ci":  ci.iloc[:, 1].values,
            },
            index=future_idx,
        )
    except Exception as e:
        print(f"[Forecaster] SARIMA failed ({e}); using seasonal naïve fallback.")
        naive = seasonal_naive_forecast(fit_series, n_steps, period=min(7, len(fit_series)))
        future_idx = pd.date_range(last_date, periods=n_steps + 1, freq=freq_label)[1:]
        sigma = float(fit_series.std()) * 1.5
        out = pd.DataFrame(
            {
                "forecast":  naive,
                "lower_ci":  naive - 1.645 * sigma,
                "upper_ci":  naive + 1.645 * sigma,
            },
            index=future_idx,
        )

    out["forecast"]  = np.clip(out["forecast"],  0, None)
    out["lower_ci"]  = np.clip(out["lower_ci"],  0, None)
    out["upper_ci"]  = np.clip(out["upper_ci"],  0, None)

    if use_daily:
        # Expand daily forecast back to hourly for display
        out = out.resample("h").interpolate("linear")

    return out
