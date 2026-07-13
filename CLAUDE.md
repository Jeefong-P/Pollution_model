# PM2.5 Pollution Analysis Model

## What this project is
A PM2.5 air quality analysis and forecasting system with an interactive dashboard.
It generates realistic synthetic hourly data (Bangkok-like climate), computes AQI,
trains ML models to predict PM2.5, and forecasts 7 days ahead.

## How to run

### First time setup
```
setup.bat          # installs deps, runs pipeline, launches dashboard
```

### After setup
```
python run.py                  # regenerate data + retrain models
python run.py --skip-train     # skip training, just reprocess data
launch_dashboard.bat           # open dashboard at http://localhost:8501
```

## Project structure
```
src/
  aqi_calculator.py       EPA 2024 AQI formula (linear interpolation per breakpoints)
  data_generator.py       Synthetic hourly PM2.5 + meteorology dataset
  statistical_analysis.py Descriptive stats, exceedance, correlations, OLS trend
  ml_model.py             Random Forest + XGBoost with lag/rolling feature engineering
  forecaster.py           SARIMA time-series forecasting (daily, s=7)
dashboard/app.py          Streamlit 5-page interactive dashboard
run.py                    Main pipeline: data -> AQI -> stats -> train -> save
data/                     Generated CSVs (auto-created by run.py)
models/                   Saved .pkl model files (auto-created by run.py)
```

## Key math

**AQI formula (EPA 2024 breakpoints):**
```
AQI = ((I_hi - I_lo) / (C_hi - C_lo)) * (C - C_lo) + I_lo
```
PM2.5 24-hr breakpoints: Good 0-9, Moderate 9.1-35.4, USG 35.5-55.4,
Unhealthy 55.5-125.4, Very Unhealthy 125.5-225.4, Hazardous 225.5+

**Synthetic data physics model:**
```
PM2.5(t) = base + seasonal(t) + diurnal(t) + weekday_effect
         + wind_dispersion(t) + humidity_hygroscopic(t)
         + temperature_inversion(t) + AR(1) noise
```

**ML features:** PM2.5 lags (1/2/3/6/12/24h), rolling mean+std (3/6/24h),
cyclical time encoding (sin/cos for hour, month, doy), met variables,
wind×temperature interaction term.

## Data date range
Controlled by `start`/`end` args in `src/data_generator.py` and the call in `run.py`.
Default is 2023–2024. Update `run_pipeline()` in `run.py` to change the range.

## Dependencies
numpy, pandas, scipy, scikit-learn, xgboost, statsmodels, plotly, streamlit, joblib

## Known issues / notes
- `DataFrame.last()` was removed in pandas 2.x — use `.loc[idx >= idx[-1] - pd.Timedelta(...)]` instead
- Windows console encoding: avoid non-ASCII characters in print() statements (use ug/m3 not μg/m³)
- SARIMA can be slow on large hourly series; `use_daily=True` in forecaster aggregates to daily first
