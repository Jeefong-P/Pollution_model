"""
Main entry point for the PM2.5 Pollution Analysis Pipeline.

Usage:
    python run.py              # generate data + train models
    python run.py --dashboard  # also launch the Streamlit dashboard
    python run.py --skip-train # use cached models, just run dashboard
"""

import argparse
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).parent
DATA_DIR   = BASE / "data"
MODEL_DIR  = BASE / "models"
DASH_APP   = BASE / "dashboard" / "app.py"

sys.path.insert(0, str(BASE))
from src.data_generator    import generate_dataset
from src.statistical_analysis import (
    descriptive_stats, rolling_daily_stats, exceedance_summary,
    diurnal_profile, seasonal_profile, weekday_profile
)
from src.ml_model import train, build_features
from src.aqi_calculator import series_to_aqi


def run_pipeline(skip_train: bool = False):
    import pandas as pd

    # ── 1. Data generation ───────────────────────────────────────────────────
    csv_path = DATA_DIR / "pm25_raw.csv"
    if csv_path.exists():
        print("[Pipeline] Loading cached data...")
        df = pd.read_csv(csv_path, parse_dates=["datetime"], index_col="datetime")
    else:
        print("[Pipeline] Generating synthetic dataset (2 years hourly)...")
        df = generate_dataset(
            start="2016-01-01",
            end="2026-07-14",
            city="BangkokSim",
            output_dir=DATA_DIR,
        )

    # ── 2. AQI computation ───────────────────────────────────────────────────
    print("[Pipeline] Computing AQI...")
    aqi_df = series_to_aqi(df["pm25"])
    df["aqi"]      = aqi_df["aqi"].values
    df["aqi_cat"]  = aqi_df["category"].values
    df["aqi_color"]= aqi_df["color"].values
    df.to_csv(DATA_DIR / "pm25_with_aqi.csv")

    # ── 3. Statistical analysis ──────────────────────────────────────────────
    print("[Pipeline] Running statistical analysis...")
    stats = descriptive_stats(df["pm25"])
    print(f"  Mean PM2.5 : {stats['mean']:.1f} ug/m3")
    print(f"  Median     : {stats['median']:.1f} ug/m3")
    print(f"  Max        : {stats['max']:.1f} ug/m3")
    print(f"  WHO exceed : {stats['who_exceedance_pct']:.1f}%")
    print(f"  EPA exceed : {stats['epa_exceedance_pct']:.1f}%")

    daily_df = rolling_daily_stats(df)
    daily_df.to_csv(DATA_DIR / "pm25_daily.csv")

    exceed_df = exceedance_summary(df)
    exceed_df.to_csv(DATA_DIR / "exceedance_summary.csv", index=False)

    diurnal_df  = diurnal_profile(df)
    seasonal_df = seasonal_profile(df)
    weekday_df  = weekday_profile(df)
    diurnal_df.to_csv(DATA_DIR / "diurnal_profile.csv",  index=False)
    seasonal_df.to_csv(DATA_DIR / "seasonal_profile.csv", index=False)
    weekday_df.to_csv(DATA_DIR  / "weekday_profile.csv",  index=False)

    # ── 4. ML model training ─────────────────────────────────────────────────
    if not skip_train:
        print("[Pipeline] Training ML models (RF + XGB)...")
        results = train(df, model_dir=MODEL_DIR, n_cv_folds=5)
        # Save predictions on full dataset for dashboard
        X, y, feat_cols = build_features(df)
        rf_pred  = results["rf"]["model"].predict(X)
        pred_df  = X[[]].copy()
        pred_df["actual"] = y.values
        pred_df["rf_pred"] = rf_pred
        if "xgb" in results:
            pred_df["xgb_pred"]  = results["xgb"]["model"].predict(X)
            pred_df["ens_pred"]  = (pred_df["rf_pred"] + pred_df["xgb_pred"]) / 2
        pred_df.to_csv(DATA_DIR / "ml_predictions.csv")

        # Save feature importances
        results["rf"]["feature_importance"].to_csv(MODEL_DIR / "rf_importance.csv", header=["importance"])
        if "xgb" in results:
            results["xgb"]["feature_importance"].to_csv(MODEL_DIR / "xgb_importance.csv", header=["importance"])

    print("[Pipeline] Done. Data and models ready.")
    return df


def main():
    parser = argparse.ArgumentParser(description="PM2.5 Pollution Analysis Pipeline")
    parser.add_argument("--dashboard",  action="store_true", help="Launch Streamlit dashboard after pipeline")
    parser.add_argument("--skip-train", action="store_true", help="Skip model training (use cached models)")
    args = parser.parse_args()

    run_pipeline(skip_train=args.skip_train)

    if args.dashboard:
        print("\n[Pipeline] Launching dashboard at http://localhost:8501 ...")
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(DASH_APP), "--server.headless", "false"])


if __name__ == "__main__":
    main()
