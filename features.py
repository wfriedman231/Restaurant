"""
Shared feature engineering for the Restaurant Demand Forecasting project.

The training notebook and the Streamlit app both import this file, so the app
builds model inputs exactly the way the model was trained. If you change a
feature here, retrain the model and re-export the artifacts.
"""

import numpy as np
import pandas as pd

# The model's input columns, in the order the model expects them.
FEATURES = [
    # Calendar
    "dow",                 # day of week, 0 = Monday ... 6 = Sunday
    "month",
    "day_of_month",
    "is_weekend",
    "holiday_flg",         # national holiday
    "prev_day_off",        # the day before was a weekend or holiday
    "next_day_off",        # the next day is a weekend or holiday (e.g. Fridays, holiday eves)
    # Weather
    "avg_temperature",     # degrees C
    "precipitation",       # mm
    # Reservations made at least one day in advance
    "reserve_visitors",
    # Restaurant profile (computed from the training period only)
    "store_mean",
    "store_median",
    "store_dow_mean",
    "store_dow_median",
    "store_days_open",
    "genre_code",
    "pref_code",
    "latitude",
    "longitude",
]

DOW_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def prefecture_of(area_name: str) -> str:
    """'Tōkyō-to Shibuya-ku Shibuya' -> 'Tōkyō-to'."""
    return str(area_name).split(" ")[0]


def add_calendar_features(df: pd.DataFrame, holiday_dates) -> pd.DataFrame:
    """Add calendar columns to a frame with a datetime column `visit_date`.

    holiday_dates: a set (or list) of pandas Timestamps that are national holidays.
    """
    out = df.copy()
    d = pd.to_datetime(out["visit_date"])
    hol = set(pd.to_datetime(list(holiday_dates)).normalize())

    def is_off(day):
        return (day.dt.dayofweek >= 5) | day.dt.normalize().isin(hol)

    out["dow"] = d.dt.dayofweek
    out["month"] = d.dt.month
    out["day_of_month"] = d.dt.day
    out["is_weekend"] = (d.dt.dayofweek >= 5).astype(int)
    out["holiday_flg"] = d.dt.normalize().isin(hol).astype(int)
    out["prev_day_off"] = is_off(d - pd.Timedelta(days=1)).astype(int)
    out["next_day_off"] = is_off(d + pd.Timedelta(days=1)).astype(int)
    return out


def compute_store_profiles(visits: pd.DataFrame, stores: pd.DataFrame,
                           genres: list, prefectures: list):
    """Summarise each restaurant's typical demand from a history of visits.

    visits: columns air_store_id, visit_date, visitors (the TRAINING period only,
            so test-period information never leaks into the features).
    stores: columns air_store_id, air_genre_name, air_area_name, latitude, longitude.

    Returns (store_table, store_dow_table).
    """
    v = visits.copy()
    v["dow"] = pd.to_datetime(v["visit_date"]).dt.dayofweek

    overall = (v.groupby("air_store_id")["visitors"]
                 .agg(store_mean="mean", store_median="median", store_days_open="count")
                 .reset_index())
    by_dow = (v.groupby(["air_store_id", "dow"])["visitors"]
                .agg(store_dow_mean="mean", store_dow_median="median", dow_days_open="count")
                .reset_index())

    st = stores[["air_store_id", "air_genre_name", "air_area_name",
                 "latitude", "longitude"]].copy()
    st["prefecture"] = st["air_area_name"].map(prefecture_of)
    st["genre_code"] = st["air_genre_name"].map({g: i for i, g in enumerate(genres)}).fillna(-1).astype(int)
    st["pref_code"] = st["prefecture"].map({p: i for i, p in enumerate(prefectures)}).fillna(-1).astype(int)
    st = st.merge(overall, on="air_store_id", how="inner")
    return st, by_dow


def attach_store_profiles(df: pd.DataFrame, store_table: pd.DataFrame,
                          store_dow_table: pd.DataFrame) -> pd.DataFrame:
    """Join restaurant profile columns onto rows that already have `dow`."""
    keep = ["air_store_id", "store_mean", "store_median", "store_days_open",
            "genre_code", "pref_code", "latitude", "longitude"]
    out = df.merge(store_table[keep], on="air_store_id", how="left")
    out = out.merge(store_dow_table[["air_store_id", "dow", "store_dow_mean", "store_dow_median"]],
                    on=["air_store_id", "dow"], how="left")
    # A restaurant that has never opened on this weekday: fall back to its overall level.
    out["store_dow_mean"] = out["store_dow_mean"].fillna(out["store_mean"])
    out["store_dow_median"] = out["store_dow_median"].fillna(out["store_median"])
    return out


def to_model_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Select model columns in the right order, as floats."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise KeyError(f"Missing feature columns: {missing}")
    return df[FEATURES].astype(float)
