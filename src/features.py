"""Feature engineering: one row per (district, origin month t).
Target = log(observed level at t+12) - log(3-month trailing mean level at t)."""
import numpy as np
import pandas as pd

HORIZON = 12


def _per_district(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("rent", "price"):
        lg = np.log(df[f"{col}_eur_m2"])
        sm = lg.rolling(3, min_periods=3).mean()          # smoothed log level (damps sampling noise)
        out[f"{col}_level"] = sm
        for k in (3, 6, 12):
            out[f"{col}_g{k}"] = sm - sm.shift(k)
        out[f"{col}_g12_prev"] = sm.shift(12) - sm.shift(24)
        out[f"{col}_accel"] = (sm - sm.shift(6)) - (sm.shift(6) - sm.shift(12))
        out[f"{col}_target"] = lg.shift(-HORIZON) - sm
    out["d_rate_3"] = df["mortgage_rate"] - df["mortgage_rate"].shift(3)
    out["d_rate_6"] = df["mortgage_rate"] - df["mortgage_rate"].shift(6)
    out["d_rate_12"] = df["mortgage_rate"] - df["mortgage_rate"].shift(12)
    out["d_unemp_12"] = df["unemployment"] - df["unemployment"].shift(12)
    return out


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.sort_values(["city", "district", "month"]).reset_index(drop=True)
    df = pd.concat([_per_district(g) for _, g in df.groupby(["city", "district"])], ignore_index=True)
    for col in ("rent", "price"):
        df[f"{col}_rel_level"] = df[f"{col}_level"] - df.groupby(["city", "month"])[f"{col}_level"].transform("mean")
    df["gross_yield"] = df["rent_level"] - df["price_level"] + np.log(12)
    df["months_to_transit_opening"] = df["months_to_transit_opening"].fillna(120).clip(-36, 120)
    for c in df["city"].unique():
        df[f"city_{c}"] = (df["city"] == c).astype(int)
    return df


FEATURES = [
    "rent_g3", "rent_g6", "rent_g12", "rent_g12_prev", "rent_accel", "rent_rel_level",
    "price_g3", "price_g6", "price_g12", "price_g12_prev", "price_accel", "price_rel_level",
    "gross_yield",
    "mortgage_rate", "d_rate_3", "d_rate_6", "d_rate_12", "inflation", "gdp_growth", "unemployment",
    "d_unemp_12", "income_growth_yoy", "pop_growth_yoy", "transit_score",
    "months_to_transit_opening", "dev_pipeline_per_1000", "central", "rent_regulation",
    "covid_period", "city_Berlin", "city_Munich", "city_Frankfurt",
]
