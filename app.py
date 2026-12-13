"""
Restaurant Demand Planner: Streamlit app.

Forecasts daily guests for a restaurant from the calendar, weather and advance
reservations, then turns the forecast into staffing and prep recommendations.
The model and lookup tables in ./model are produced by notebooks/train_model.ipynb.
"""

import hashlib
import inspect
import json
import math
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import holidays as holidays_lib
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from features import (DOW_NAMES, add_calendar_features, attach_store_profiles, compute_store_profiles,
                      to_model_matrix)

st.set_page_config(page_title="Restaurant Demand Planner", page_icon="🍽️", layout="wide")

ROOT = Path(__file__).parent
# Look in model/ first; fall back to the repo root in case the files were uploaded without their folder.
MODEL_DIR = ROOT / "model" if (ROOT / "model" / "model.joblib").exists() else ROOT
SAMPLE_CSV = next((p for p in [ROOT / "sample_data" / "sakura_lane_izakaya.csv",
                               ROOT / "sakura_lane_izakaya.csv"] if p.exists()),
                  ROOT / "sample_data" / "sakura_lane_izakaya.csv")
CUSTOM_ID = "custom_restaurant"
# (min, max, default, step) for each money input, per currency. Defaults are editable rules of thumb.
CURRENCIES = {
    "US$": {"symbol": "$", "wage": (5.0, 60.0, 18.0, 0.5), "avg_check": (5.0, 200.0, 28.0, 1.0),
            "food_cost": (1.0, 80.0, 8.5, 0.5)},
    "¥ (JPY)": {"symbol": "¥", "wage": (500.0, 10000.0, 1200.0, 50.0), "avg_check": (500.0, 30000.0, 3500.0, 100.0),
                "food_cost": (100.0, 10000.0, 1050.0, 50.0)},
}
BLUE, ORANGE, INK, MUTED, BAND, FLAG = "#257de0", "#f47230", "#191919", "#666666", "#b6d5f8", "#d03238"


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    return joblib.load(MODEL_DIR / "model.joblib")


@st.cache_data(show_spinner=False)
def load_tables():
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    stores = pd.read_csv(MODEL_DIR / "stores.csv")
    store_dow = pd.read_csv(MODEL_DIR / "store_dow.csv")
    month_wx = pd.read_csv(MODEL_DIR / "store_month_weather.csv")
    history = pd.read_csv(MODEL_DIR / "history.csv.gz", parse_dates=["visit_date"])
    holdout = pd.read_csv(MODEL_DIR / "holdout_daily.csv", parse_dates=["visit_date"])
    importance = pd.read_csv(MODEL_DIR / "feature_importance.csv")
    return meta, stores, store_dow, month_wx, history, holdout, importance


if not (MODEL_DIR / "model.joblib").exists():
    st.title("🍽️ Restaurant Demand Planner")
    st.error("No trained model found. Run `notebooks/train_model.ipynb` in Colab and upload "
             "the `model/` folder it produces to this repository.")
    st.stop()

try:
    model = load_model()
except Exception as exc:  # usually a scikit-learn version mismatch
    st.error(f"The model file couldn't be loaded ({exc}). Make sure `requirements.txt` pins the "
             "same scikit-learn version the notebook used.")
    st.stop()

META, STORES, STORE_DOW, MONTH_WX, HISTORY, HOLDOUT, IMPORTANCE = load_tables()
Q_LOW, Q_HIGH = META["interval"]["q_low"], META["interval"]["q_high"]


# ---------------------------------------------------------------- helpers
@st.cache_data(show_spinner=False)
def holiday_set(years: tuple) -> set:
    """Japanese national holidays: the training calendar plus the `holidays` package for other years."""
    days = {pd.Timestamp(d) for d in META["holidays"]}
    for y in years:
        days |= {pd.Timestamp(d) for d in holidays_lib.Japan(years=y).keys()}
    return days


def typical_conditions(store_id: str, day: date) -> dict:
    ts = pd.Timestamp(day)
    own = MONTH_WX[MONTH_WX.air_store_id == store_id]
    wx = own[own.month == ts.month]
    if wx.empty and len(own):  # no history for this month: use the nearest month this restaurant has
        gap = (own.month - ts.month).abs()
        wx = own.loc[[np.minimum(gap, 12 - gap).idxmin()]]
    sd = STORE_DOW[(STORE_DOW.air_store_id == store_id) & (STORE_DOW.dow == ts.dayofweek)]
    return {
        "temp": float(wx.typical_temp.iloc[0]) if len(wx) else 15.0,
        "precip": float(wx.typical_precip.iloc[0]) if len(wx) else 0.0,
        "reservations": int(round(sd.typical_reservations.iloc[0])) if len(sd) else 0,
        "dow_mean": float(sd.store_dow_mean.iloc[0]) if len(sd) else np.nan,
        "dow_median": float(sd.store_dow_median.iloc[0]) if len(sd) else np.nan,
        "dow_days_open": int(sd.dow_days_open.iloc[0]) if len(sd) else 0,
    }


def forecast(store_id: str, rows: pd.DataFrame, no_show_pct: float = 0.0) -> pd.DataFrame:
    """rows: visit_date, avg_temperature, precipitation, reserve_visitors, holiday (bool).

    Confirmed bookings (less the no-show allowance) are a minimum: the forecast is never
    below the guests already booked. If the model's number is lower, the forecast and its
    range are shifted up to the bookings.
    """
    rows = rows.copy()
    rows["visit_date"] = pd.to_datetime(rows["visit_date"])
    rows["air_store_id"] = store_id
    years = tuple(sorted({d.year for d in rows.visit_date} | {(d + pd.Timedelta(days=1)).year for d in rows.visit_date}))
    feats = add_calendar_features(rows, holiday_set(years))
    if "holiday" in rows:  # the manager's override wins
        feats["holiday_flg"] = rows["holiday"].astype(int).values
    feats = attach_store_profiles(feats, STORES, STORE_DOW)
    log_pred = model.predict(to_model_matrix(feats))
    pred, low, high = np.expm1(log_pred), np.expm1(log_pred + Q_LOW), np.expm1(log_pred + Q_HIGH)
    floor = rows["reserve_visitors"].astype(float).values * (1 - no_show_pct / 100)
    lift = np.clip(floor - pred, 0, None)          # how far the model fell short of bookings
    rows["model_expected"] = pred
    rows["booked_floor"] = floor
    rows["raised"] = lift > 0
    rows["expected"] = pred + lift
    rows["low"] = np.maximum(low + lift, floor)
    rows["high"] = high + lift
    return rows


def staffing_plan(guests_expected: float, guests_high: float, a: dict) -> dict:
    plan_for = guests_high if a["plan_busy"] else guests_expected
    servers = max(1, math.ceil(plan_for / a["guests_per_server"]))
    cooks = max(1, math.ceil(plan_for / a["guests_per_cook"]))
    prep = math.ceil(plan_for * (1 + a["buffer"] / 100))
    labor_cost = (servers + cooks) * a["shift_hours"] * a["wage"]
    revenue = guests_expected * a["avg_check"]
    return {"plan_for": plan_for, "servers": servers, "cooks": cooks, "prep": prep,
            "labor_cost": labor_cost, "food_cost": prep * a["food_cost"], "revenue": revenue,
            "labor_pct": 100 * labor_cost / revenue if revenue else np.nan}


FEATURE_LABELS = {
    "dow": "Day of week", "month": "Month", "day_of_month": "Day of month", "is_weekend": "Weekend",
    "holiday_flg": "Public holiday", "prev_day_off": "Day after a day off", "next_day_off": "Day before a day off",
    "avg_temperature": "Temperature", "precipitation": "Rain", "reserve_visitors": "Advance reservations",
    "store_mean": "Restaurant's average", "store_median": "Restaurant's median",
    "store_dow_mean": "Restaurant's weekday average", "store_dow_median": "Restaurant's weekday median",
    "store_days_open": "Days of history", "genre_code": "Cuisine", "pref_code": "Prefecture",
    "latitude": "Latitude", "longitude": "Longitude",
}


def money(x: float, a: dict) -> str:
    return f"{a['currency']}{x:,.0f}"


def money_delta(x: float, a: dict) -> str:
    if round(x) == 0:
        return "same"
    return f"{'+' if x > 0 else '−'}{a['currency']}{abs(x):,.0f}"


_HAS_DELTA_ARROW = "delta_arrow" in inspect.signature(st.metric).parameters


def metric(col, label, value, delta=None, **kw):
    """st.metric, without the up arrow when the comparison is 'same'."""
    if delta == "same" and _HAS_DELTA_ARROW:
        kw["delta_arrow"] = "off"
    col.metric(label, value, delta, **kw)


def pct_delta(ratio: float) -> str:
    return "same" if abs(ratio) < 0.005 else f"{ratio:+.0%}"


def count_delta(x: float) -> str:
    return f"{x:+,.0f}" if round(x) != 0 else "same"


def c_to_f(c: float) -> float:
    return c * 9 / 5 + 32


OUTLIER_HIGH, OUTLIER_LOW = 4, 10   # flag days above 4x or below 1/10 of the restaurant's median


COLUMN_ALIASES = {
    "date": ["date", "visit_date", "day"],
    "visitors": ["visitors", "guests", "covers", "customers"],
    "reservations": ["reservations", "reserve_visitors", "booked", "bookings"],
    "avg_temperature": ["avg_temperature", "temperature", "temp", "temp_c"],
    "precipitation": ["precipitation", "rain", "rain_mm", "precip"],
}


def read_restaurant_csv(file):
    """Read a restaurant's own daily history. Needs date + visitors; the rest is optional.

    Returns (history, notes). Rows that share a date (e.g. one row per shift) are combined:
    guests and bookings are added up, and the day's weather is counted once.
    """
    raw = pd.read_csv(file)
    lower = {c.lower().strip(): c for c in raw.columns}
    out = pd.DataFrame()
    for std, names in COLUMN_ALIASES.items():
        hit = next((lower[n] for n in names if n in lower), None)
        if hit is not None:
            out[std] = raw[hit]
    if not {"date", "visitors"} <= set(out.columns):
        raise ValueError("The file needs at least a `date` column and a `visitors` column.")
    out["visit_date"] = pd.to_datetime(out.pop("date"), errors="coerce")
    out["visitors"] = pd.to_numeric(out["visitors"], errors="coerce")
    for c in ["reservations", "avg_temperature", "precipitation"]:
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["visit_date", "visitors"])
    out = out[out.visitors > 0]
    dup_dates = int(out.visit_date.duplicated(keep=False).groupby(out.visit_date).any().sum())
    agg = {"visitors": "sum"}
    agg.update({c: "sum" for c in ["reservations"] if c in out})
    agg.update({c: "mean" for c in ["avg_temperature", "precipitation"] if c in out})
    out = out.groupby("visit_date", as_index=False).agg(agg)
    if len(out) < 28:
        raise ValueError(f"Only {len(out)} usable days found. Upload at least 4 weeks of history.")
    has_res = "reservations" in out
    out["reserve_visitors"] = out["reservations"].fillna(0) if has_res else 0
    out = out.drop(columns=["reservations"], errors="ignore").sort_values("visit_date")
    # Days far outside the restaurant's normal range: possible typos or one-off events.
    med = out.visitors.median()
    out["flagged"] = (out.visitors > OUTLIER_HIGH * med) | (out.visitors < med / OUTLIER_LOW)
    notes = {"duplicate_dates": dup_dates, "has_reservations": has_res,
             "has_weather": {"avg_temperature", "precipitation"} <= set(out.columns), "median": med}
    return out, notes


def build_custom_tables(hist: pd.DataFrame, name: str, genre: str, pref: str):
    """Turn an uploaded history into the same lookup tables the Kaggle restaurants have."""
    peers = STORES[STORES.prefecture == pref]
    lat, lon = (peers.latitude.median(), peers.longitude.median()) if len(peers) else (35.68, 139.7)
    info = pd.DataFrame([{"air_store_id": CUSTOM_ID, "air_genre_name": genre,
                          "air_area_name": f"{pref} · {name}", "latitude": lat, "longitude": lon}])
    v = hist.assign(air_store_id=CUSTOM_ID)
    st_tbl, st_dow = compute_store_profiles(v, info, META["genres"], META["prefectures"])
    st_tbl["area_short"], st_tbl["label"] = name, f"⭐ {name}"
    v["dow"] = v.visit_date.dt.dayofweek
    typ = v.groupby("dow")["reserve_visitors"].median().rename("typical_reservations").reset_index()
    st_dow = st_dow.merge(typ, on="dow", how="left").fillna({"typical_reservations": 0})
    if {"avg_temperature", "precipitation"} <= set(v.columns):
        v["month"] = v.visit_date.dt.month
        wx = (v.groupby("month").agg(typical_temp=("avg_temperature", "mean"),
                                     typical_precip=("precipitation", "median")).reset_index())
    else:  # no weather in the file: borrow typical weather from restaurants in the same area
        pool = MONTH_WX[MONTH_WX.air_store_id.isin(peers.air_store_id)] if len(peers) else MONTH_WX
        wx = pool.groupby("month")[["typical_temp", "typical_precip"]].median().reset_index()
    wx["air_store_id"] = CUSTOM_ID
    recent = v[v.visit_date >= v.visit_date.max() - pd.Timedelta(days=119)][
        ["air_store_id", "visit_date", "visitors", "reserve_visitors"]]
    return st_tbl, st_dow, wx, recent


def backtest_custom(hist: pd.DataFrame, weeks: int = 6) -> dict:
    """Score the model on the uploaded restaurant's last few weeks, using only earlier data for its profile."""
    cut = hist.visit_date.max() - pd.Timedelta(weeks=weeks)
    train, test = hist[hist.visit_date <= cut], hist[hist.visit_date > cut].copy()
    if len(train) < 28 or len(test) < 7:
        return {}
    info = STORES[STORES.air_store_id == CUSTOM_ID][["air_store_id", "air_genre_name", "air_area_name",
                                                       "latitude", "longitude"]]
    st_tbl, st_dow = compute_store_profiles(train.assign(air_store_id=CUSTOM_ID), info,
                                            META["genres"], META["prefectures"])
    test["air_store_id"] = CUSTOM_ID
    for c, default in [("avg_temperature", 15.0), ("precipitation", 0.0)]:
        if c not in test:
            test[c] = default
    years = tuple(sorted({d.year for d in test.visit_date} | {d.year + 1 for d in test.visit_date}))
    feats = attach_store_profiles(add_calendar_features(test, holiday_set(years)), st_tbl, st_dow)
    test["forecast"] = np.expm1(model.predict(to_model_matrix(feats)))
    lag = hist.set_index("visit_date")["visitors"]
    test["last_week"] = test.visit_date.map(lambda d: lag.get(d - pd.Timedelta(days=7), np.nan))
    test["last_week"] = test["last_week"].fillna(pd.Series(feats["store_dow_mean"].values, index=test.index))
    mae = lambda col: float(np.mean(np.abs(test[col] - test.visitors)))
    return {"days": len(test), "start": test.visit_date.min().date(), "end": test.visit_date.max().date(),
            "mae": mae("forecast"), "mae_base": mae("last_week"),
            "wape": 100 * float(np.abs(test.forecast - test.visitors).sum() / test.visitors.sum()),
            "detail": test[["visit_date", "visitors", "forecast", "last_week"]]}


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Restaurant")
    source = st.radio("Data source", ["Dataset restaurants", "My restaurant (CSV)"], horizontal=True)
    CUSTOM_HIST, FLAGGED, EXCLUDED = None, pd.DataFrame(), False
    if source == "Dataset restaurants":
        prefs = ["All areas"] + sorted(STORES.prefecture.unique())
        pref = st.selectbox("Area", prefs)
        pool = STORES if pref == "All areas" else STORES[STORES.prefecture == pref]
        genre = st.selectbox("Cuisine", ["All cuisines"] + sorted(pool.air_genre_name.unique()))
        if genre != "All cuisines":
            pool = pool[pool.air_genre_name == genre]
        pool = pool.sort_values("label")
        store_id = st.selectbox("Restaurant", pool.air_store_id,
                                format_func=lambda s: STORES.set_index("air_store_id").at[s, "label"])
        DATA_SIG = "dataset"
    else:
        upload = st.file_uploader("Daily history (CSV)", type="csv",
                                  help="Columns: date, visitors, and optionally reservations, "
                                       "avg_temperature (°C), precipitation (mm).")
        if upload is None:
            st.caption("No file uploaded, so the sample restaurant *Sakura Lane Izakaya* is shown.")
        # Fingerprint of the data, so every input resets when a different file is loaded.
        DATA_SIG = hashlib.md5(upload.getvalue()).hexdigest()[:10] if upload is not None else "sample"
        default_name = Path(upload.name).stem.replace("_", " ").title() if upload else "Sakura Lane Izakaya"
        name = st.text_input("Restaurant name", default_name)
        genre = st.selectbox("Closest cuisine", META["genres"],
                             index=META["genres"].index("Izakaya") if "Izakaya" in META["genres"] else 0)
        tokyo = [i for i, p in enumerate(META["prefectures"]) if p.startswith("T")]
        pref = st.selectbox("Area", META["prefectures"], index=tokyo[0] if tokyo else 0)
        try:
            CUSTOM_HIST, NOTES = read_restaurant_csv(upload if upload is not None else SAMPLE_CSV)
        except Exception as exc:
            st.error(f"Couldn't read that file: {exc}")
            st.stop()
        if NOTES["duplicate_dates"]:
            st.info(f"{NOTES['duplicate_dates']} date(s) appeared on more than one row. They were combined: "
                    "guests and bookings added together, and the day's weather counted once.")
        if not NOTES["has_reservations"]:
            st.info("No reservations column, so bookings start at 0. Enter them in the planner if you have them.")
        FLAGGED = CUSTOM_HIST[CUSTOM_HIST.flagged]
        if len(FLAGGED):
            lines = "\n".join(f"- {r.visit_date:%b %d, %Y}: {r.visitors:,.0f} guests" for r in FLAGGED.head(8).itertuples())
            st.warning(f"**{len(FLAGGED)} day(s) look unusual** compared with a typical "
                       f"{NOTES['median']:.0f} guests. Check whether each was a real event or a typo:\n{lines}")
            EXCLUDED = st.checkbox("Leave these days out of the forecast", value=True, key=f"excl_{DATA_SIG}")
            if EXCLUDED:
                CUSTOM_HIST = CUSTOM_HIST[~CUSTOM_HIST.flagged]
        c_tbl, c_dow, c_wx, c_recent = build_custom_tables(CUSTOM_HIST.drop(columns="flagged"), name, genre, pref)
        STORES = pd.concat([STORES, c_tbl], ignore_index=True)
        STORE_DOW = pd.concat([STORE_DOW, c_dow], ignore_index=True)
        MONTH_WX = pd.concat([MONTH_WX, c_wx], ignore_index=True)
        HISTORY = pd.concat([HISTORY, c_recent], ignore_index=True)
        store_id = CUSTOM_ID

    st.divider()
    st.header("⚙️ Planning assumptions")
    st.caption("Optional. These rules of thumb turn the forecast into a staffing and prep plan. "
               "They change the **plan and costs**, not the guest forecast.")
    assumptions = {}
    with st.expander("👥 Staffing", expanded=False):
        assumptions["plan_busy"] = st.radio(
            "Staff and prep for", ["Expected demand", "A busy day (top of range)"],
            help="**Expected demand** plans for the most likely number of guests. **A busy day** plans for "
                 "the top of the 80% likely range: more labor cost, but service holds up if it gets busy."
        ) != "Expected demand"
        assumptions["guests_per_server"] = st.number_input(
            "Guests one server can handle per shift", 5, 80, 20,
            help="How many guests (covers) one server looks after over a whole shift. "
                 "Full-service restaurants often plan around 15–30.")
        assumptions["guests_per_cook"] = st.number_input(
            "Guests one cook can handle per shift", 10, 150, 35,
            help="How many guests' meals one kitchen staff member can prepare over a shift. "
                 "Depends on how complex the menu is.")
        assumptions["shift_hours"] = st.number_input(
            "Shift length (hours)", 2.0, 12.0, 6.0, 0.5,
            help="Paid hours per staff member per day, used to work out labor cost.")
    with st.expander("💴 Costs and revenue", expanded=False):
        currency = st.radio("Currency", list(CURRENCIES), horizontal=True, key="currency",
                            help="Shows money in US dollars or Japanese yen. Nothing is converted: every "
                                 "cost and revenue figure comes from the amounts you enter below, so enter "
                                 "them in the currency you pick.")
        cur = CURRENCIES[currency]
        assumptions["currency"] = cur["symbol"]
        assumptions["wage"] = st.number_input(
            f"Hourly wage ({cur['symbol']})", *cur["wage"], key=f"wage_{currency}",
            help="Average hourly pay per staff member, including any payroll costs you want counted.")
        assumptions["avg_check"] = st.number_input(
            f"Average spend per guest ({cur['symbol']})", *cur["avg_check"], key=f"check_{currency}",
            help="Average check per guest (revenue ÷ guests). Used for expected revenue.")
        assumptions["food_cost"] = st.number_input(
            f"Food cost per guest ({cur['symbol']})", *cur["food_cost"], key=f"food_{currency}",
            help="Ingredient cost of one guest's meal. Restaurants often aim for food costs of about "
                 "28–35% of the average spend.")
    with st.expander("🍱 Prep and bookings", expanded=False):
        assumptions["buffer"] = st.slider(
            "Extra prep buffer (%)", 0, 40, 10,
            help="Extra portions on top of the guests you plan for, to cover larger orders, mistakes and "
                 "waste. 10% means 110 portions for 100 guests.")
        assumptions["no_show"] = st.slider(
            "Expected no-shows (%)", 0, 50, 0,
            help="Share of booked guests you expect not to arrive. The forecast never goes below booked "
                 "guests minus this allowance.")
    st.caption("Defaults are general rules of thumb, not figures for this restaurant.")

# Let the user know the plan was updated when an assumption changes.
_sig = json.dumps(assumptions, sort_keys=True)
if st.session_state.get("_assumptions_sig") not in (None, _sig):
    st.toast("Plan updated with your new assumptions. The guest forecast stays the same.", icon="✅")
st.session_state["_assumptions_sig"] = _sig

store = STORES.set_index("air_store_id").loc[store_id]

# ---------------------------------------------------------------- header
st.title("🍽️ Restaurant Demand Planner")
st.markdown(f"**{store.air_genre_name}** · {store.air_area_name}  \n"
            f"On a typical day serves about **{store.store_median:.0f} guests** (median) "
            f"(based on {int(store.store_days_open)} days of history).")

st.markdown("Forecast how many guests to expect and get a **staffing and prep plan** for that day. "
            "Choose a restaurant in the sidebar, set the day's conditions, then read the plan.")
with st.expander("👋 New here? How to use this app (1-minute guide)"):
    st.markdown("""
1. **Pick a restaurant** in the sidebar: one from the dataset, or upload your own daily history as a CSV
   (with no file, the sample restaurant *Sakura Lane Izakaya* is used).
2. **📅 Daily planner:** choose a date and adjust the weather, holiday and bookings. The forecast and the
   recommended plan update straight away. Small grey notes compare each figure with a typical day.
3. **Save scenarios** at the bottom of the Daily planner to compare plans side by side,
   for example a dry day against a rainy one.
4. **⚙️ Planning assumptions** (sidebar, optional): set staff ratios, wages, spend per guest and currency
   to match your restaurant. Each one has a ⓘ explaining it.
5. **🗓️ Week ahead:** plan seven days at once, edit any day, and download the plan.
6. **📈 History** and **🔍 Model performance** show the data behind the forecast and how accurate it is.

The model learned from Japanese restaurants, so holidays follow Japan's calendar.
""")

tab_day, tab_week, tab_hist, tab_model, tab_about = st.tabs(
    ["📅 Daily planner", "🗓️ Week ahead", "📈 History", "🔍 Model performance", "ℹ️ About"])

# ---------------------------------------------------------------- daily planner
with tab_day:
    c1, c2 = st.columns([1, 2], gap="large")
    with c1:
        st.subheader("Inputs")
        day = st.date_input("Date", date.today() + timedelta(days=1))
        typ = typical_conditions(store_id, day)
        key = f"{store_id}_{DATA_SIG}_{day}"
        auto_holiday = pd.Timestamp(day) in holiday_set((day.year,))
        is_holiday = st.checkbox("Public holiday", value=auto_holiday, key=f"hol_{key}",
                                 help="Filled in from the Japanese holiday calendar. Tick it to test a holiday.")
        temp = st.slider("Average temperature (°C)", -10.0, 40.0, round(typ["temp"], 1), 0.5, key=f"t_{key}")
        st.caption(f"≈ {c_to_f(temp):.0f} °F · typical for this month: {typ['temp']:.1f} °C")
        precip = st.slider("Rain (mm)", 0.0, 100.0, round(typ["precip"], 1), 0.5, key=f"p_{key}",
                           help="Daily total. 1–5 mm is light rain, 20+ mm is heavy.")
        reservations = st.number_input("Guests already booked (reservations)", 0, 500,
                                       typ["reservations"], key=f"r_{key}",
                                       help="Reservations made at least a day ahead. "
                                            f"Typical for a {DOW_NAMES[day.weekday()]}: {typ['reservations']}.")

    row = pd.DataFrame([{"visit_date": day, "avg_temperature": temp, "precipitation": precip,
                         "reserve_visitors": reservations, "holiday": is_holiday}])
    f = forecast(store_id, row, assumptions["no_show"]).iloc[0]
    plan = staffing_plan(f.expected, f.high, assumptions)
    # A "typical" day for comparison: this restaurant's median guests on this weekday.
    dname = DOW_NAMES[day.weekday()][:3]
    typ_guests = typ["dow_median"] if not np.isnan(typ["dow_median"]) and typ["dow_median"] > 0 else None
    typ_plan = staffing_plan(typ_guests, typ_guests * math.exp(Q_HIGH), assumptions) if typ_guests else None

    def vs_typ(key, fmt):
        return fmt(plan[key] - typ_plan[key]) if typ_plan else None

    with c2:
        st.subheader(f"{DOW_NAMES[day.weekday()]}, {day:%B %d, %Y}")
        if typ["dow_days_open"] < 5:
            st.warning(f"This restaurant rarely opens on {DOW_NAMES[day.weekday()]}s "
                       f"({typ['dow_days_open']} days in the data), so treat this forecast with caution.")
        m1, m2, m3, m4 = st.columns(4)
        delta = pct_delta(f.expected / typ_guests - 1) if typ_guests else None
        metric(m1, "Expected guests", f"{f.expected:.0f}", delta, delta_color="off")
        metric(m2, "Likely range (80%)", f"{f.low:.0f} – {f.high:.0f}")
        metric(m3, "Already booked", f"{reservations}",
                  f"{assumptions['no_show']}% no-shows assumed" if assumptions["no_show"] else None,
                  delta_color="off")
        metric(m4, "Expected revenue", money(plan["revenue"], assumptions),
                  vs_typ("revenue", lambda x: money_delta(x, assumptions)), delta_color="off")
        if typ_guests:
            st.caption(f"Grey figures under each number compare with a typical {DOW_NAMES[day.weekday()]} "
                       f"at this restaurant (about {typ_guests:.0f} guests), using the same assumptions.")
        if f.raised:
            st.info(f"**Raised to match bookings.** The model alone predicted {f.model_expected:.0f} guests, "
                    f"fewer than the {f.booked_floor:.0f} expected from {reservations} bookings"
                    + (f" (after {assumptions['no_show']}% no-shows)" if assumptions["no_show"] else "")
                    + ". The forecast and its range were shifted up so the plan covers everyone booked. "
                      "This restaurant rarely had this many advance bookings in its history, so walk-ins "
                      "on top of them are a rough estimate.")

        st.markdown(f"##### Recommended plan · for **{plan['plan_for']:.0f} guests**")
        p1, p2, p3, p4 = st.columns(4)
        metric(p1, "Servers", plan["servers"], vs_typ("servers", count_delta), delta_color="off")
        metric(p2, "Kitchen staff", plan["cooks"], vs_typ("cooks", count_delta), delta_color="off")
        metric(p3, "Portions to prep", plan["prep"], vs_typ("prep", count_delta), delta_color="off")
        metric(p4, "Labor cost", money(plan["labor_cost"], assumptions),
                  vs_typ("labor_cost", lambda x: money_delta(x, assumptions)), delta_color="off")
        st.caption(f"Labor is {plan['labor_pct']:.0f}% of expected revenue. "
                   f"Food cost for planned prep: {money(plan['food_cost'], assumptions)}. "
                   + "Change the ratios under ⚙️ Planning assumptions in the sidebar.")

        # What-if: how does rain change the forecast, everything else held fixed?
        grid = pd.DataFrame({"precipitation": np.arange(0, 100.1, 2.5)})  # the slider's full range
        grid = grid.assign(visit_date=day, avg_temperature=temp,
                           reserve_visitors=reservations, holiday=is_holiday)
        g = forecast(store_id, grid, assumptions["no_show"])
        base = alt.Chart(g).encode(x=alt.X("precipitation:Q", title="Rain (mm)"))
        band = base.mark_area(color=BAND, opacity=0.6).encode(
            y=alt.Y("low:Q", title="Guests"), y2="high:Q")
        line = base.mark_line(color=BLUE, strokeWidth=2).encode(
            y="expected:Q",
            tooltip=[alt.Tooltip("precipitation:Q", title="Rain (mm)"),
                     alt.Tooltip("expected:Q", title="Expected guests", format=".0f"),
                     alt.Tooltip("low:Q", title="Low", format=".0f"),
                     alt.Tooltip("high:Q", title="High", format=".0f")])
        now = alt.Chart(pd.DataFrame({"x": [precip]})).mark_rule(color=MUTED, strokeDash=[4, 4]).encode(x="x:Q")
        st.markdown("##### What if it rains?")
        st.altair_chart((band + line + now).properties(height=220), width="stretch")
        st.caption("Expected guests (line) and 80% range (shaded) at different rain levels, "
                   "with your other inputs held fixed. The dashed line is your current input.")

    # ---- compare scenarios
    st.divider()
    st.markdown("##### 🔁 Compare scenarios")
    st.caption("Save the current inputs and plan, change something (rain, bookings, an assumption), "
               "save again, and compare them side by side. Saved scenarios last until you close or refresh the page.")
    scen = st.session_state.setdefault("scenarios", [])
    current = {
        "Scenario": "", "Restaurant": store.label if "label" in store else store_id,
        "Date": f"{day:%a %b %d}", "Temp °C": round(temp, 1), "Rain mm": round(precip, 1),
        "Booked": int(reservations), "Holiday": "Yes" if is_holiday else "No",
        "Plan for": "Busy day" if assumptions["plan_busy"] else "Expected",
        "Guests": round(f.expected), "Range": f"{f.low:.0f}–{f.high:.0f}",
        "Servers": plan["servers"], "Kitchen": plan["cooks"], "Prep": plan["prep"],
        "Labor": money(plan["labor_cost"], assumptions), "Revenue": money(plan["revenue"], assumptions),
        "Labor % of revenue": f"{plan['labor_pct']:.0f}%",
        "Assumptions": (f"{assumptions['guests_per_server']} guests/server, {assumptions['guests_per_cook']}/cook, "
                        f"{money(assumptions['wage'], assumptions)}/hr, {assumptions['buffer']}% buffer, "
                        f"{assumptions['no_show']}% no-shows"),
    }
    s1, s2, s3 = st.columns([3, 1, 1], vertical_alignment="bottom")
    label = s1.text_input("Scenario name", placeholder=f"Scenario {len(scen) + 1}", key="scenario_name")
    if s2.button("💾 Save scenario", width="stretch"):
        scen.append({**current, "Scenario": label.strip() or f"Scenario {len(scen) + 1}"})
        st.toast(f"Saved “{scen[-1]['Scenario']}”.", icon="💾")
    if s3.button("Clear all", width="stretch", disabled=not scen):
        scen.clear()
        st.rerun()
    if scen:
        table = pd.DataFrame(scen + [{**current, "Scenario": "▶ Current (not saved)"}])
        base = scen[0]
        table.insert(table.columns.get_loc("Guests") + 1, f"Guests vs “{base['Scenario']}”",
                     [count_delta(g - base["Guests"]) if i else "—" for i, g in enumerate(table["Guests"])])
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download scenarios (CSV)", table.to_csv(index=False), file_name="scenarios.csv",
                           mime="text/csv")
    else:
        st.info("No scenarios saved yet. Save one to start comparing.")

# ---------------------------------------------------------------- week ahead
with tab_week:
    start = st.date_input("Week starting", date.today() + timedelta(days=1), key="week_start")
    days = [start + timedelta(days=i) for i in range(7)]
    hols = holiday_set(tuple(sorted({d.year for d in days})))
    defaults = []
    for d in days:
        t = typical_conditions(store_id, d)
        defaults.append({"Date": d, "Day": DOW_NAMES[d.weekday()],
                         "Holiday": pd.Timestamp(d) in hols,
                         "Temp °C": round(t["temp"], 1), "Rain mm": round(t["precip"], 1),
                         "Reservations": t["reservations"]})
    st.markdown("Start from typical conditions for this restaurant, then **edit any cell** "
                "with the latest weather forecast or bookings.")
    edited = st.data_editor(
        pd.DataFrame(defaults), hide_index=True, width="stretch",
        key=f"week_{store_id}_{DATA_SIG}_{start}",
        disabled=["Date", "Day"],
        column_config={
            "Date": st.column_config.DateColumn(format="ddd MMM D"),
            "Temp °C": st.column_config.NumberColumn(min_value=-10, max_value=40, step=0.5),
            "Rain mm": st.column_config.NumberColumn(min_value=0, max_value=200, step=0.5),
            "Reservations": st.column_config.NumberColumn(min_value=0, max_value=500, step=1),
        })

    wk = forecast(store_id, pd.DataFrame({
        "visit_date": edited["Date"], "avg_temperature": edited["Temp °C"],
        "precipitation": edited["Rain mm"], "reserve_visitors": edited["Reservations"],
        "holiday": edited["Holiday"]}), assumptions["no_show"])
    plans = pd.DataFrame([staffing_plan(r.expected, r.high, assumptions) for r in wk.itertuples()])
    wk = pd.concat([wk.reset_index(drop=True), plans], axis=1)
    wk["Day"] = wk.visit_date.dt.strftime("%a %b %d")

    # A typical week for comparison: each day's median guests for this restaurant.
    tw = []
    for d in days:
        med = typical_conditions(store_id, d)["dow_median"]
        med = 0 if np.isnan(med) else med
        tw.append({"guests": med, **staffing_plan(med, med * math.exp(Q_HIGH), assumptions)})
    tw = pd.DataFrame(tw)
    note = ""
    t1, t2, t3, t4 = st.columns(4)
    metric(t1, "Guests this week", f"{wk.expected.sum():,.0f}",
              f"{pct_delta(wk.expected.sum() / tw.guests.sum() - 1)}{note}" if tw.guests.sum() else None,
              delta_color="off")
    metric(t2, "Staff shifts", f"{int(wk.servers.sum() + wk.cooks.sum())}",
              count_delta(wk.servers.sum() + wk.cooks.sum() - tw.servers.sum() - tw.cooks.sum()) + note,
              delta_color="off")
    metric(t3, "Labor cost", money(wk.labor_cost.sum(), assumptions),
              money_delta(wk.labor_cost.sum() - tw.labor_cost.sum(), assumptions) + note, delta_color="off")
    metric(t4, "Food cost (planned prep)", money(wk.food_cost.sum(), assumptions),
              money_delta(wk.food_cost.sum() - tw.food_cost.sum(), assumptions) + note, delta_color="off")
    st.caption("Grey figures compare with a typical week: this restaurant's usual (median) guests for each "
               "weekday, with the same planning assumptions.")

    order = list(wk["Day"])
    bars = alt.Chart(wk).mark_bar(color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=28).encode(
        x=alt.X("Day:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("expected:Q", title="Guests"),
        tooltip=[alt.Tooltip("Day:N"),
                 alt.Tooltip("expected:Q", title="Expected guests", format=".0f"),
                 alt.Tooltip("low:Q", title="Low", format=".0f"),
                 alt.Tooltip("high:Q", title="High", format=".0f"),
                 alt.Tooltip("servers:Q", title="Servers"),
                 alt.Tooltip("cooks:Q", title="Kitchen staff")])
    whiskers = alt.Chart(wk).mark_rule(color=INK, strokeWidth=1.5).encode(
        x=alt.X("Day:N", sort=order), y="low:Q", y2="high:Q")
    st.altair_chart((bars + whiskers).properties(height=300), width="stretch")
    st.caption("Bars show expected guests; the black lines show the 80% likely range.")

    wk["Booked"] = edited["Reservations"].values
    wk["Note"] = np.where(wk["raised"], "Raised to bookings", "")
    if wk["raised"].any():
        st.info("Some days were **raised to match bookings**: the model predicted fewer guests than were "
                "already booked, so those days plan for at least the booked guests.")
    show = wk[["Day", "Booked", "expected", "low", "high", "servers", "cooks", "prep", "labor_cost", "food_cost",
               "Note"]].rename(
        columns={"expected": "Expected", "low": "Low", "high": "High", "servers": "Servers",
                 "cooks": "Kitchen", "prep": "Prep portions", "labor_cost": "Labor", "food_cost": "Food"})
    st.dataframe(show.round(0), hide_index=True, width="stretch",
                 column_config={"Labor": st.column_config.NumberColumn(format=f"{assumptions['currency']}%d"),
                                "Food": st.column_config.NumberColumn(format=f"{assumptions['currency']}%d")})
    st.download_button("Download this week's plan (CSV)", show.round(1).to_csv(index=False),
                       key=f"dl_{store_id}_{DATA_SIG}_{start}",
                       file_name=f"plan_{start}.csv", mime="text/csv")

# ---------------------------------------------------------------- history
with tab_hist:
    h = HISTORY[HISTORY.air_store_id == store_id].copy()
    last_day = h.visit_date.max().date() if len(h) else META["data_end"]
    st.markdown(f"Daily guests and advance reservations for the last 120 days of data "
                f"(this restaurant's history ends {last_day}).")
    if h.empty:
        st.info("No recent history for this restaurant.")
    else:
        long = h.melt(id_vars="visit_date", value_vars=["visitors", "reserve_visitors"],
                      var_name="series", value_name="guests")
        long["series"] = long["series"].map({"visitors": "Guests served",
                                             "reserve_visitors": "Booked in advance"})
        chart = alt.Chart(long).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=20)).encode(
            x=alt.X("visit_date:T", title=None),
            y=alt.Y("guests:Q", title="Guests"),
            color=alt.Color("series:N", title=None,
                            scale=alt.Scale(domain=["Guests served", "Booked in advance"], range=[BLUE, ORANGE]),
                            legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("visit_date:T", title="Date"), alt.Tooltip("series:N", title=""),
                     alt.Tooltip("guests:Q", title="Guests")])
        layers = chart
        # Circle unusual days the manager chose to keep; excluded days are left off the chart entirely.
        flag_recent = FLAGGED[FLAGGED.visit_date >= h.visit_date.min()] if len(FLAGGED) and not EXCLUDED else FLAGGED.iloc[0:0]
        if len(flag_recent):
            flags = alt.Chart(flag_recent.assign(label="⚠ Check this day")).mark_point(
                shape="circle", size=180, filled=False, strokeWidth=2.5, color=FLAG).encode(
                x="visit_date:T", y="visitors:Q",
                tooltip=[alt.Tooltip("visit_date:T", title="Date"), alt.Tooltip("visitors:Q", title="Guests"),
                         alt.Tooltip("label:N", title="")])
            flag_text = flags.mark_text(dy=-16, color=FLAG, fontWeight="bold").encode(text="label:N")
            layers = chart + flags + flag_text
        st.altair_chart(layers.properties(height=320).interactive(bind_y=False), width="stretch")
        if len(flag_recent):
            st.caption("Circled days are far outside this restaurant's normal range and are included in the "
                       "forecast. Tick the box in the sidebar to leave them out.")
        elif EXCLUDED and len(FLAGGED):
            st.caption("Left out of the forecast and this chart: "
                       + ", ".join(f"{r.visit_date:%b %d} ({r.visitors:,.0f} guests)" for r in FLAGGED.itertuples())
                       + ". Untick the box in the sidebar to include them.")

        by_dow = STORE_DOW[STORE_DOW.air_store_id == store_id].sort_values("dow").copy()
        by_dow["Day"] = by_dow.dow.map(lambda d: DOW_NAMES[d][:3])
        dchart = alt.Chart(by_dow).mark_bar(color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=28).encode(
            x=alt.X("Day:N", sort=[d[:3] for d in DOW_NAMES], title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("store_dow_median:Q", title="Typical guests (median)"),
            tooltip=[alt.Tooltip("Day:N"), alt.Tooltip("store_dow_median:Q", title="Typical guests", format=".0f"),
                     alt.Tooltip("dow_days_open:Q", title="Days in data")])
        st.markdown("##### Typical guests by weekday")
        st.altair_chart(dchart.properties(height=240), width="stretch")

        if CUSTOM_HIST is not None:
            bt = backtest_custom(CUSTOM_HIST)
            if bt:
                st.markdown("##### How well does the model fit this restaurant?")
                st.markdown(f"We built this restaurant's profile from its data **before {bt['start']}**, "
                            f"then forecast the {bt['days']} days from {bt['start']} to {bt['end']} "
                            "and compared with what actually happened.")
                b1, b2, b3 = st.columns(3)
                b1.metric("MAE", f"{bt['mae']:.1f} guests")
                b2.metric("WAPE", f"{bt['wape']:.1f}%")
                b3.metric("Same day last week (baseline MAE)", f"{bt['mae_base']:.1f} guests")
                det = bt["detail"].melt(id_vars="visit_date", var_name="series", value_name="guests")
                nm = {"visitors": "Actual", "forecast": "Model forecast", "last_week": "Same day last week"}
                det["series"] = det["series"].map(nm)
                bchart = alt.Chart(det).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=24)).encode(
                    x=alt.X("visit_date:T", title=None),
                    y=alt.Y("guests:Q", title="Guests"),
                    color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                                    scale=alt.Scale(domain=list(nm.values()), range=[INK, BLUE, ORANGE])),
                    strokeDash=alt.StrokeDash("series:N", legend=None, scale=alt.Scale(
                        domain=list(nm.values()), range=[[1, 0], [1, 0], [5, 4]])),
                    tooltip=[alt.Tooltip("visit_date:T", title="Date"), alt.Tooltip("series:N", title=""),
                             alt.Tooltip("guests:Q", format=".0f")])
                st.altair_chart(bchart.properties(height=300), width="stretch")

# ---------------------------------------------------------------- model performance
with tab_model:
    ho = META["holdout"]
    st.markdown(f"Models were trained on data before **{ho['start']}** and tested on the "
                f"6 weeks that followed (**{ho['start']} to {ho['end']}**), which the model never saw. "
                f"Scores cover {META['n_restaurants']} restaurants.")
    mt = pd.DataFrame(META["metrics"]).set_index("model")
    rf_row, base_row = mt.loc["Random forest"], mt.loc["Same day last week"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("MAE", f"{rf_row['MAE']:.1f} guests", help="Average miss per restaurant per day")
    k2.metric("RMSE", f"{rf_row['RMSE']:.1f} guests", help="Like MAE, but big misses count more")
    k3.metric("WAPE", f"{rf_row['WAPE_%']:.1f}%", help="Total error as a share of total guests")
    gain = 1 - rf_row["MAE"] / base_row["MAE"]
    k4.metric("Error vs. last-week baseline", f"{abs(gain):.0%} {'lower' if gain >= 0 else 'higher'}",
              help="MAE of the random forest compared with simply reusing last week's number")
    st.dataframe(mt[["MAE", "RMSE", "WAPE_%", "Bias"]].round(2), width="stretch",
                 column_config={"WAPE_%": st.column_config.NumberColumn("WAPE (%)"),
                                "Bias": st.column_config.NumberColumn(
                                    help="Average (prediction − actual). Negative = under-forecasts.")})

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("##### What the model relies on")
        imp = IMPORTANCE.sort_values("importance", ascending=False).head(12).copy()
        imp["feature"] = imp["feature"].map(lambda f: FEATURE_LABELS.get(f, f))
        ichart = alt.Chart(imp).mark_bar(color=BLUE, cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=16).encode(
            x=alt.X("importance:Q", title="Importance"),
            y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
            tooltip=[alt.Tooltip("feature:N"), alt.Tooltip("importance:Q", format=".3f")])
        st.altair_chart(ichart.properties(height=340), width="stretch")
    with c2:
        st.markdown("##### Test period: total daily guests, all restaurants")
        hl = HOLDOUT.melt(id_vars="visit_date", value_vars=["actual", "random_forest", "last_week"],
                          var_name="series", value_name="guests")
        names = {"actual": "Actual", "random_forest": "Random forest", "last_week": "Same day last week"}
        hl["series"] = hl["series"].map(names)
        hchart = alt.Chart(hl).mark_line(strokeWidth=2).encode(
            x=alt.X("visit_date:T", title=None),
            y=alt.Y("guests:Q", title="Guests", scale=alt.Scale(zero=False)),
            color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=list(names.values()), range=[INK, BLUE, ORANGE])),
            strokeDash=alt.StrokeDash("series:N", legend=None,
                                      scale=alt.Scale(domain=list(names.values()), range=[[1, 0], [1, 0], [5, 4]])),
            tooltip=[alt.Tooltip("visit_date:T", title="Date"), alt.Tooltip("series:N", title=""),
                     alt.Tooltip("guests:Q", format=",.0f")])
        st.altair_chart(hchart.properties(height=340), width="stretch")

    ec = META["error_cost"]
    st.markdown(f"##### Cost of forecast errors\nAssuming each guest we **didn't** plan for costs "
                f"${ec['under']:.0f} (lost sales, slow service) and each planned guest who didn't come costs "
                f"${ec['over']:.0f} (idle labor, waste):")
    st.caption("These evaluation costs are fixed US-dollar assumptions from the training notebook; "
               "the currency switch in the sidebar doesn't change them.")
    st.dataframe(pd.Series(ec["per_model"], name="$ per restaurant per day").round(2).to_frame(),
                 width="stretch")
    st.caption(f"The 80% range covered {META['interval']['coverage_on_test']:.0%} of test days. "
               f"Trained with scikit-learn {META['versions']['scikit-learn']}.")

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown(f"""
### The business problem
Restaurants that misjudge demand either overstaff and over-prep (wasted labor and food) or
understaff and run out (slow service, lost sales). This app forecasts daily guests and turns the
forecast into a staffing and prep plan a manager can adjust.

### How it works
- **Data:** {META['n_rows']:,} restaurant-days from the Kaggle *Recruit Restaurant Visitor Forecasting*
  dataset (Japanese restaurants, Jan 2016 – Apr 2017), joined to observed weather from each restaurant's
  nearest weather station and to reservations made at least a day ahead.
- **Model:** a random forest regression that predicts guests from the calendar (weekday, month, holidays and
  the days around them), weather, advance reservations, and each restaurant's own typical demand.
- **Evaluation:** a time-based split. The model was scored on 6 weeks it never saw, against simple baselines.
- **Recommendations:** rules of thumb (guests per server, guests per cook, prep buffer) applied to the
  forecast. These are assumptions, not learned from data, and are editable in the sidebar.

### Limitations
- **Old, foreign data.** The data covers Japanese restaurants in 2016–17. A real deployment would retrain on
  the restaurant's own point-of-sale data.
- **Weather inputs.** The model learned from *observed* weather, but planning uses *forecasts*, which are less
  accurate further ahead.
- **Reservations are incomplete.** Only bookings from two reservation systems are counted.
- **New restaurants.** Restaurants with no history (cold start) can't be forecast well.
- **Correlation, not causation.** The what-if tools show what the model has learned, not guaranteed effects.
- **No hourly detail.** Forecasts are daily; real schedules are built shift by shift.
""")
