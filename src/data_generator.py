"""
Realistic synthetic PM2.5 dataset generator — Bangkok / Northern Thailand profile.

Typical real-world ranges this model targets:
  Wet season    (Jun–Oct): 15–40  ug/m3  (AQI ~60–110)
  Cool-dry      (Nov–Jan): 40–90  ug/m3  (AQI ~110–160)
  Burning season(Feb–May): 80–250 ug/m3  (AQI ~160–300), spikes to 400+

Physical model (hourly):
    PM25(t) = base
            + seasonal(t)         # burning-season peak (~April), wet-season trough
            + burning_event(t)    # random agricultural burn episodes (Feb–May)
            + diurnal(t)          # bimodal rush-hour peaks 07:00 and 21:00
            + weekday_effect(t)   # weekdays > weekends
            + wind_dispersion(t)  # high wind lowers concentration
            + humidity_effect(t)  # hygroscopic growth above 70% RH
            + inversion_effect(t) # cold nights trap pollutants
            + eps(t)              # AR-1 correlated noise

All concentrations in ug/m3.  Met units: degC, %, m/s.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_dataset(
    start: str = "2016-01-01",
    end: str = "2026-07-14",
    city: str = "BangkokSim",
    seed: int = 42,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="h")
    n = len(idx)

    doy  = idx.day_of_year.to_numpy(dtype=float)   # 1-365/366
    hour = idx.hour.to_numpy(dtype=float)
    dow  = idx.dayofweek.to_numpy()                 # 0=Mon, 6=Sun
    year = idx.year.to_numpy()

    # ── Meteorological fields ────────────────────────────────────────────────

    # Temperature (degC): Bangkok mean ~29, range 24-38
    T_seasonal = 4  * np.cos(2 * np.pi / 365 * (doy - 196))   # slight cool in Dec-Jan
    T_diurnal  = 6  * np.sin(2 * np.pi / 24  * (hour - 6))    # peak ~14:00
    T_noise    = rng.normal(0, 1.2, n)
    temperature = 29 + T_seasonal + T_diurnal + T_noise

    # Relative humidity (%): very humid in wet season (Jun-Oct)
    RH_seasonal = 20 * np.cos(2 * np.pi / 365 * (doy - 270))  # peak humidity ~Oct
    RH_diurnal  = -8 * np.sin(2 * np.pi / 24  * (hour - 6))   # lower at noon
    RH_noise    = rng.normal(0, 5, n)
    humidity = np.clip(65 + RH_seasonal + RH_diurnal + RH_noise, 20, 100)

    # Wind speed (m/s): stronger in wet season (monsoon), calmer in burning season
    WS_seasonal = 1.2 * np.cos(2 * np.pi / 365 * (doy - 270 + 90))
    ws_mean = np.clip(2.0 + WS_seasonal, 0.3, 8)
    wind_speed = rng.lognormal(np.log(ws_mean), 0.5)
    wind_speed = np.clip(wind_speed, 0.1, 18)

    wind_direction = rng.uniform(0, 360, n)

    # ── PM2.5 component model ─────────────────────────────────────────────────

    # Base background — Bangkok urban baseline
    base = 45.0

    # Seasonal: burning season peaks ~day 100 (April 10), wet trough ~day 230 (Aug 18)
    # Amplitude 40 means: April ~+40, August ~-40 from base
    seasonal = 40 * np.cos(2 * np.pi / 365 * (doy - 100))

    # Burning season episodes (Feb–May, doy 32–150): random high-pollution events
    # Model as a compound Poisson process — random spikes that persist 12-72h
    burning_event = np.zeros(n)
    in_burning = (doy >= 32) & (doy <= 150)
    # Probability of an event starting each hour during burning season
    event_prob = np.where(in_burning, 0.003, 0.0)
    i = 0
    while i < n:
        if rng.random() < event_prob[i]:
            duration = int(rng.integers(12, 73))           # 12-72 h episode
            intensity = rng.uniform(80, 280)               # additional ug/m3
            end_i = min(i + duration, n)
            # Triangular shape: ramp up, sustain, ramp down
            half = (end_i - i) // 2
            ramp_up   = np.linspace(0, intensity, half)
            ramp_down = np.linspace(intensity, 0, end_i - i - half)
            burning_event[i:end_i] += np.concatenate([ramp_up, ramp_down])
            i = end_i
        else:
            i += 1

    # Diurnal: bimodal peaks at 07:30 (rush) and 21:00 (evening traffic + cooking)
    morning_peak  = 20 * np.exp(-0.5 * ((hour - 7.5)  / 1.5) ** 2)
    evening_peak  = 15 * np.exp(-0.5 * ((hour - 21.0) / 2.0) ** 2)
    midnight_wrap = 15 * np.exp(-0.5 * ((hour - 24.0) / 2.0) ** 2)
    diurnal = morning_peak + evening_peak + midnight_wrap

    # Weekday vs weekend: industrial/traffic lower on weekends
    is_weekend = (dow >= 5).astype(float)
    weekday_effect = -10 * is_weekend

    # Wind dispersion: inverse relationship — strong wind = better dispersion
    wind_dispersion = -18 * (1 - np.exp(-wind_speed / 3))

    # Humidity: hygroscopic particle growth above 70% RH
    humidity_effect = np.where(humidity > 70, 0.15 * (humidity - 70), 0)

    # Temperature inversion: cold calm nights trap pollutants (T < 24 for Bangkok)
    inversion_effect = np.where(temperature < 24, 2.0 * (24 - temperature), 0)

    # AR-1 correlated noise (phi=0.88 captures hourly autocorrelation)
    phi     = 0.88
    sigma_e = 8.0
    eps = np.zeros(n)
    eps[0] = rng.normal(0, sigma_e)
    for i in range(1, n):
        eps[i] = phi * eps[i - 1] + rng.normal(0, sigma_e * np.sqrt(1 - phi ** 2))

    pm25_raw = (
        base
        + seasonal
        + burning_event
        + diurnal
        + weekday_effect
        + wind_dispersion
        + humidity_effect
        + inversion_effect
        + eps
    )
    pm25 = np.clip(pm25_raw, 3.0, 600.0)

    # ── Assemble DataFrame ───────────────────────────────────────────────────
    df = pd.DataFrame(
        {
            "datetime":       idx,
            "pm25":           pm25.round(2),
            "temperature":    temperature.round(2),
            "humidity":       humidity.round(2),
            "wind_speed":     wind_speed.round(2),
            "wind_direction": wind_direction.round(1),
            "hour":           hour.astype(int),
            "day_of_week":    dow,
            "day_of_year":    doy.astype(int),
            "month":          idx.month,
            "is_weekend":     (dow >= 5).astype(int),
            "city":           city,
        }
    )
    df = df.set_index("datetime")

    if output_dir is not None:
        p = Path(output_dir)
        p.mkdir(parents=True, exist_ok=True)
        df.to_csv(p / "pm25_raw.csv")
        print(f"[DataGenerator] Saved {len(df):,} rows -> {p / 'pm25_raw.csv'}")

    return df
