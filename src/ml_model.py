"""
PM2.5 prediction with an ensemble of:
  - Random Forest Regressor
  - XGBoost Regressor

Feature engineering:
  - Temporal: hour, month, day_of_week, is_weekend, day_of_year
  - Meteorological: temperature, humidity, wind_speed, wind_direction
  - Lag features: PM2.5 at t-1, t-2, t-3, t-6, t-12, t-24 hours
  - Rolling stats: 3h/6h/24h rolling mean & std of PM2.5
  - Interaction: wind_speed × temperature (stability proxy)

Evaluation:
  - RMSE, MAE, R², MAPE
  - Feature importance (Gini for RF, gain for XGB)
"""

import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

warnings.filterwarnings("ignore")


# ── Feature engineering ──────────────────────────────────────────────────────

def _add_lag_features(df: pd.DataFrame, col: str = "pm25") -> pd.DataFrame:
    lags = [1, 2, 3, 6, 12, 24]
    for lag in lags:
        df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df


def _add_rolling_features(df: pd.DataFrame, col: str = "pm25") -> pd.DataFrame:
    for w in [3, 6, 24]:
        df[f"{col}_roll{w}m"] = df[col].shift(1).rolling(w).mean()
        df[f"{col}_roll{w}s"] = df[col].shift(1).rolling(w).std()
    return df


FEATURE_COLS: list[str] = []  # populated by build_features()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return feature matrix (X) and target vector (y)."""
    d = df.copy()
    d = _add_lag_features(d)
    d = _add_rolling_features(d)

    # Interaction term
    d["wind_temp_interaction"] = d["wind_speed"] * d["temperature"]
    # Cyclical encoding for hour and month
    d["hour_sin"] = np.sin(2 * np.pi * d["hour"] / 24)
    d["hour_cos"] = np.cos(2 * np.pi * d["hour"] / 24)
    d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12)
    d["doy_sin"] = np.sin(2 * np.pi * d["day_of_year"] / 365)
    d["doy_cos"] = np.cos(2 * np.pi * d["day_of_year"] / 365)

    feature_cols = [
        # lag features
        *[f"pm25_lag{l}" for l in [1, 2, 3, 6, 12, 24]],
        # rolling
        *[f"pm25_roll{w}{s}" for w in [3, 6, 24] for s in ["m", "s"]],
        # meteorology
        "temperature", "humidity", "wind_speed", "wind_direction",
        # temporal (cyclical)
        "hour_sin", "hour_cos", "month_sin", "month_cos", "doy_sin", "doy_cos",
        # categorical
        "day_of_week", "is_weekend",
        # interaction
        "wind_temp_interaction",
    ]

    d = d.dropna(subset=feature_cols + ["pm25"])
    X = d[feature_cols]
    y = d["pm25"]
    return X, y, feature_cols


# ── Metrics ──────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1e-6, None))) * 100)
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MAPE": mape}


# ── Training ─────────────────────────────────────────────────────────────────

def train(
    df: pd.DataFrame,
    model_dir: str | Path | None = None,
    n_cv_folds: int = 5,
) -> dict:
    """
    Train RF and (optionally) XGB on time-series CV splits.
    Returns dict with models, metrics, and feature importances.
    """
    X, y, feat_cols = build_features(df)
    tscv = TimeSeriesSplit(n_splits=n_cv_folds)

    results = {}

    # ── Random Forest ────────────────────────────────────────────────────────
    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=4,
        n_jobs=-1,
        random_state=42,
    )
    rf_metrics_cv = []
    for train_idx, val_idx in tscv.split(X):
        rf.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = rf.predict(X.iloc[val_idx])
        rf_metrics_cv.append(compute_metrics(y.iloc[val_idx].values, pred))

    rf.fit(X, y)  # final fit on all data
    rf_importance = pd.Series(rf.feature_importances_, index=feat_cols).sort_values(ascending=False)
    cv_mean = {k: float(np.mean([m[k] for m in rf_metrics_cv])) for k in ["RMSE", "MAE", "R2", "MAPE"]}
    results["rf"] = {
        "model": rf,
        "cv_metrics": cv_mean,
        "feature_importance": rf_importance,
        "feature_cols": feat_cols,
    }
    print(f"[RF] CV RMSE={cv_mean['RMSE']:.2f}  MAE={cv_mean['MAE']:.2f}  R²={cv_mean['R2']:.4f}")

    # ── XGBoost ──────────────────────────────────────────────────────────────
    if HAS_XGB:
        xgb_model = xgb.XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        xgb_metrics_cv = []
        for train_idx, val_idx in tscv.split(X):
            xgb_model.fit(
                X.iloc[train_idx], y.iloc[train_idx],
                eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],
                verbose=False,
            )
            pred = xgb_model.predict(X.iloc[val_idx])
            xgb_metrics_cv.append(compute_metrics(y.iloc[val_idx].values, pred))

        xgb_model.fit(X, y, verbose=False)
        xgb_importance = pd.Series(
            xgb_model.feature_importances_, index=feat_cols
        ).sort_values(ascending=False)
        xgb_cv_mean = {k: float(np.mean([m[k] for m in xgb_metrics_cv])) for k in ["RMSE", "MAE", "R2", "MAPE"]}
        results["xgb"] = {
            "model": xgb_model,
            "cv_metrics": xgb_cv_mean,
            "feature_importance": xgb_importance,
            "feature_cols": feat_cols,
        }
        print(f"[XGB] CV RMSE={xgb_cv_mean['RMSE']:.2f}  MAE={xgb_cv_mean['MAE']:.2f}  R²={xgb_cv_mean['R2']:.4f}")

    # ── Ensemble average ─────────────────────────────────────────────────────
    if HAS_XGB and "xgb" in results:
        rf_pred  = rf.predict(X)
        xgb_pred = xgb_model.predict(X)
        ens_pred = (rf_pred + xgb_pred) / 2
        results["ensemble_metrics"] = compute_metrics(y.values, ens_pred)

    results["X"] = X
    results["y"] = y

    # ── Persist models ───────────────────────────────────────────────────────
    if model_dir is not None:
        p = Path(model_dir)
        p.mkdir(parents=True, exist_ok=True)
        joblib.dump(rf, p / "rf_model.pkl")
        if HAS_XGB and "xgb" in results:
            joblib.dump(xgb_model, p / "xgb_model.pkl")
        print(f"[ML] Models saved to {p}")

    return results


def load_models(model_dir: str | Path) -> dict:
    p = Path(model_dir)
    models = {}
    rf_path = p / "rf_model.pkl"
    if rf_path.exists():
        models["rf"] = joblib.load(rf_path)
    xgb_path = p / "xgb_model.pkl"
    if xgb_path.exists():
        models["xgb"] = joblib.load(xgb_path)
    return models


def predict(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict(X)
