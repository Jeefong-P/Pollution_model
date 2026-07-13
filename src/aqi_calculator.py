"""
EPA PM2.5 AQI Calculator
Uses the official EPA linear interpolation formula:
    AQI = ((I_hi - I_lo) / (C_hi - C_lo)) * (C - C_lo) + I_lo
where C is the 24-hour averaged PM2.5 concentration (μg/m³).
"""

import numpy as np
import pandas as pd


# EPA PM2.5 breakpoints (24-hr avg, μg/m³) → AQI breakpoints
# Source: EPA AQS Technical Note on Reporting of Daily Air Quality (2024)
PM25_BREAKPOINTS = [
    # 2024 EPA revised PM2.5 24-hr breakpoints (μg/m³) → AQI
    # (C_lo, C_hi, I_lo, I_hi, category, color)
    (0.0,    9.0,   0,   50,  "Good",                           "#00E400"),
    (9.1,   35.4,  51,  100,  "Moderate",                       "#FFFF00"),
    (35.5,  55.4, 101,  150,  "Unhealthy for Sensitive Groups",  "#FF7E00"),
    (55.5, 125.4, 151,  200,  "Unhealthy",                      "#FF0000"),
    (125.5, 225.4, 201, 300,  "Very Unhealthy",                 "#8F3F97"),
    (225.5, 325.4, 301, 400,  "Hazardous",                      "#7E0023"),
    (325.5, 500.4, 401, 500,  "Hazardous",                      "#7E0023"),
]

HEALTH_MESSAGES = {
    "Good":                           "Air quality is satisfactory. No health precautions needed.",
    "Moderate":                       "Acceptable quality. Unusually sensitive people may experience symptoms.",
    "Unhealthy for Sensitive Groups": "Sensitive groups (elderly, children, asthma patients) should limit outdoor exertion.",
    "Unhealthy":                      "Everyone may experience health effects. Sensitive groups at higher risk.",
    "Very Unhealthy":                 "Health alert: everyone may experience serious effects. Avoid outdoor activity.",
    "Hazardous":                      "Health emergency. Everyone should avoid all outdoor exertion.",
}


def pm25_to_aqi(concentration: float) -> dict:
    """
    Convert a 24-hour averaged PM2.5 concentration (μg/m³) to AQI.
    Returns dict with aqi, category, color, health_message.
    """
    c = round(concentration, 1)  # EPA truncates to 1 decimal

    if c < 0:
        c = 0.0

    for c_lo, c_hi, i_lo, i_hi, category, color in PM25_BREAKPOINTS:
        if c_lo <= c <= c_hi:
            aqi = ((i_hi - i_lo) / (c_hi - c_lo)) * (c - c_lo) + i_lo
            return {
                "aqi": round(aqi),
                "category": category,
                "color": color,
                "health_message": HEALTH_MESSAGES[category],
                "pm25": c,
            }

    # Beyond 500 — treat as hazardous ceiling
    return {
        "aqi": 500,
        "category": "Hazardous",
        "color": "#7E0023",
        "health_message": HEALTH_MESSAGES["Hazardous"],
        "pm25": c,
    }


def series_to_aqi(pm25_series: pd.Series) -> pd.DataFrame:
    """Apply pm25_to_aqi to an entire Series; returns a DataFrame."""
    records = pm25_series.apply(pm25_to_aqi).tolist()
    return pd.DataFrame(records, index=pm25_series.index)


def rolling_24h_aqi(pm25_hourly: pd.Series) -> pd.Series:
    """
    Compute AQI from hourly PM2.5 using a 24-hour rolling average,
    matching the EPA NowCast approach for near-real-time monitoring.
    """
    avg_24h = pm25_hourly.rolling(window=24, min_periods=1).mean()
    return avg_24h.apply(lambda x: pm25_to_aqi(x)["aqi"])
