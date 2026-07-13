"""
Statistical analysis of PM2.5 data:
  - Descriptive statistics
  - Seasonal / diurnal decomposition
  - Correlation with meteorological variables
  - Exceedance rates (WHO & EPA thresholds)
  - Rolling trend (OLS slope)
"""

import numpy as np
import pandas as pd
from scipy import stats


# WHO 2021 & EPA NAAQS 24-hr thresholds (μg/m³)
WHO_THRESHOLD  = 15.0
EPA_THRESHOLD  = 35.0   # 2024 revised NAAQS


def descriptive_stats(series: pd.Series) -> dict:
    """Return extended descriptive statistics for a PM2.5 series."""
    s = series.dropna()
    sk = float(stats.skew(s))
    ku = float(stats.kurtosis(s))
    return {
        "count":    int(len(s)),
        "mean":     float(s.mean()),
        "median":   float(s.median()),
        "std":      float(s.std()),
        "min":      float(s.min()),
        "p25":      float(s.quantile(0.25)),
        "p75":      float(s.quantile(0.75)),
        "p95":      float(s.quantile(0.95)),
        "p99":      float(s.quantile(0.99)),
        "max":      float(s.max()),
        "skewness": sk,
        "kurtosis": ku,
        "who_exceedance_pct": float((s > WHO_THRESHOLD).mean() * 100),
        "epa_exceedance_pct": float((s > EPA_THRESHOLD).mean() * 100),
    }


def diurnal_profile(df: pd.DataFrame, col: str = "pm25") -> pd.DataFrame:
    """Mean, median, std of PM2.5 by hour of day."""
    return (
        df.groupby("hour")[col]
        .agg(mean="mean", median="median", std="std", p25=lambda x: x.quantile(0.25), p75=lambda x: x.quantile(0.75))
        .reset_index()
    )


def seasonal_profile(df: pd.DataFrame, col: str = "pm25") -> pd.DataFrame:
    """Mean ± std of PM2.5 by month."""
    return (
        df.groupby("month")[col]
        .agg(mean="mean", median="median", std="std", max="max")
        .reset_index()
    )


def weekday_profile(df: pd.DataFrame, col: str = "pm25") -> pd.DataFrame:
    """Mean PM2.5 by day-of-week (0=Monday)."""
    return (
        df.groupby("day_of_week")[col]
        .agg(mean="mean", std="std")
        .reset_index()
    )


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson & Spearman correlations of PM2.5 with met variables."""
    cols = ["pm25", "temperature", "humidity", "wind_speed"]
    sub = df[cols].dropna()
    pearson  = sub.corr(method="pearson")
    spearman = sub.corr(method="spearman")
    return pearson, spearman


def rolling_daily_stats(df: pd.DataFrame, col: str = "pm25") -> pd.DataFrame:
    """
    Resample to daily averages and compute 7-day rolling mean + trend slope.
    OLS trend slope: β = Σ(xi-x̄)(yi-ȳ) / Σ(xi-x̄)²
    """
    daily = df[col].resample("D").mean().dropna()
    daily_df = daily.to_frame(name="daily_mean")
    daily_df["rolling_7d"]  = daily_df["daily_mean"].rolling(7,  min_periods=1).mean()
    daily_df["rolling_30d"] = daily_df["daily_mean"].rolling(30, min_periods=1).mean()

    # Rolling 30-day OLS trend slope (μg/m³/day)
    def ols_slope(y_arr):
        y = y_arr[~np.isnan(y_arr)]
        if len(y) < 3:
            return np.nan
        x = np.arange(len(y), dtype=float)
        xm, ym = x.mean(), y.mean()
        return float(np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2))

    daily_df["trend_slope_30d"] = (
        daily_df["daily_mean"].rolling(30, min_periods=10).apply(ols_slope, raw=True)
    )
    return daily_df


def exceedance_summary(df: pd.DataFrame, col: str = "pm25") -> pd.DataFrame:
    """Count days where 24-hr average exceeded WHO / EPA thresholds per year."""
    daily = df[col].resample("D").mean().dropna()
    results = []
    for year, group in daily.groupby(daily.index.year):
        results.append(
            {
                "year":              year,
                "total_days":        len(group),
                "who_exceed_days":   int((group > WHO_THRESHOLD).sum()),
                "epa_exceed_days":   int((group > EPA_THRESHOLD).sum()),
                "who_exceed_pct":    float((group > WHO_THRESHOLD).mean() * 100),
                "epa_exceed_pct":    float((group > EPA_THRESHOLD).mean() * 100),
                "mean_pm25":         float(group.mean()),
            }
        )
    return pd.DataFrame(results)
