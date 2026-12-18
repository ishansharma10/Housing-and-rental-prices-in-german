"""
Synthetic district-level housing panel for Berlin, Munich and Frankfurt.

WHY SYNTHETIC?  Granular, monthly, district-level asking-rent / purchase-price
series are not openly downloadable in a single clean file.  This module builds a
panel with the *same schema and economic mechanisms* you would assemble from
real sources, so the whole pipeline can be developed, validated and then pointed
at real data by replacing `generate_panel()` with a loader that returns the same
columns.

Mechanisms built in (all stylised, none are real measurements):
  * mortgage-rate shock 2022 -> price correction, rents decoupled / lagging up
  * population growth (incl. 2015 & 2022 inflows) raises rent/price growth
  * transport-infrastructure openings: anticipation + post-opening uplift
  * development pipeline (planned new units) dampens growth with a ~12m lag
  * Berlin rent-cap regime (2020-21, stylised) and a COVID shock to central areas
  * AR(1) momentum, city-wide shocks, district noise and measurement noise
District characteristics and transit-opening dates are illustrative.
"""
import numpy as np
import pandas as pd

START, END = "2015-01", "2026-06"

# name, rent multiplier, pop growth %/yr, income index (city=100), transit score, central flag
DISTRICTS = {
    "Berlin": [
        ("Mitte", 1.15, 1.0, 95, 95, 1), ("Friedrichshain-Kreuzberg", 1.12, 0.9, 90, 92, 1),
        ("Pankow", 1.00, 1.3, 100, 80, 0), ("Charlottenburg-Wilmersdorf", 1.18, 0.6, 115, 88, 1),
        ("Spandau", 0.85, 0.9, 85, 60, 0), ("Steglitz-Zehlendorf", 1.08, 0.5, 125, 70, 0),
        ("Tempelhof-Schoeneberg", 1.00, 0.6, 105, 80, 0), ("Neukoelln", 0.92, 0.7, 80, 82, 0),
        ("Treptow-Koepenick", 0.93, 1.2, 100, 65, 0), ("Marzahn-Hellersdorf", 0.80, 0.8, 85, 55, 0),
        ("Lichtenberg", 0.90, 1.4, 92, 75, 0), ("Reinickendorf", 0.88, 0.6, 95, 58, 0),
    ],
    "Munich": [
        ("Altstadt-Lehel", 1.30, 0.3, 140, 98, 1), ("Ludwigsvorstadt-Isarvorstadt", 1.15, 0.5, 105, 95, 1),
        ("Maxvorstadt", 1.15, 0.5, 105, 93, 1), ("Schwabing-West", 1.12, 0.4, 115, 88, 1),
        ("Au-Haidhausen", 1.10, 0.6, 110, 90, 1), ("Sendling", 0.97, 0.7, 100, 82, 0),
        ("Neuhausen-Nymphenburg", 1.08, 0.6, 115, 85, 0), ("Bogenhausen", 1.05, 0.9, 130, 75, 0),
        ("Trudering-Riem", 0.97, 1.6, 110, 65, 0), ("Pasing-Obermenzing", 0.95, 1.0, 110, 78, 0),
        ("Milbertshofen-Am Hart", 0.90, 1.3, 90, 72, 0), ("Hadern", 0.92, 0.7, 105, 68, 0),
    ],
    "Frankfurt": [
        ("Innenstadt", 1.15, 0.7, 105, 98, 1), ("Westend", 1.25, 0.5, 135, 90, 1),
        ("Nordend", 1.12, 0.7, 115, 88, 1), ("Bornheim", 1.02, 0.6, 105, 82, 0),
        ("Sachsenhausen", 1.05, 0.5, 110, 85, 0), ("Bockenheim", 1.00, 0.8, 105, 84, 0),
        ("Gallus", 0.95, 1.8, 90, 80, 0), ("Ostend", 0.98, 1.5, 100, 78, 0),
        ("Nordweststadt", 0.82, 0.6, 85, 62, 0), ("Hoechst", 0.80, 0.7, 80, 66, 0),
    ],
}

CITY = {  # 2015 base levels (EUR/m2), unemployment offset (pp), pipeline level, city drift terms
    "Berlin":    dict(rent=8.0,  price=2700, unemp_off=2.5,  pipe=5.0, mu_r=0.0012, mu_p=0.0008),
    "Munich":    dict(rent=13.5, price=5200, unemp_off=-2.0, pipe=4.0, mu_r=0.0004, mu_p=0.0006),
    "Frankfurt": dict(rent=11.0, price=3600, unemp_off=0.5,  pipe=4.5, mu_r=0.0004, mu_p=0.0006),
}

# Stylised infrastructure openings (NOT real project dates). Some lie after END (future).
TRANSIT_OPENINGS = {
    ("Berlin", "Mitte"): "2020-12", ("Berlin", "Pankow"): "2024-03", ("Berlin", "Spandau"): "2027-06",
    ("Munich", "Trudering-Riem"): "2021-06", ("Munich", "Milbertshofen-Am Hart"): "2025-01",
    ("Munich", "Pasing-Obermenzing"): "2027-12",
    ("Frankfurt", "Gallus"): "2023-12", ("Frankfurt", "Nordweststadt"): "2025-12",
    ("Frankfurt", "Ostend"): "2027-03",
}

# Stylised national macro paths (anchor month -> value), linearly interpolated.
MORTGAGE = {"2015-01": 1.7, "2016-06": 1.1, "2018-06": 1.3, "2019-12": 0.8, "2021-06": 0.9,
            "2021-12": 1.2, "2022-12": 3.8, "2023-10": 4.1, "2024-12": 3.4, "2025-12": 3.6, "2026-06": 3.5}
INFLATION = {"2015-01": 0.3, "2016-06": 0.4, "2017-12": 1.6, "2018-12": 1.7, "2019-12": 1.4,
             "2020-09": 0.0, "2021-06": 2.3, "2021-12": 5.3, "2022-12": 8.0, "2023-06": 6.2,
             "2023-12": 3.7, "2024-12": 2.3, "2025-12": 2.2, "2026-06": 2.1}
UNEMP = {"2015-01": 6.4, "2019-12": 5.0, "2020-08": 6.4, "2022-06": 5.0, "2024-12": 6.0, "2026-06": 6.3}
GDP = {"2015-01": 1.5, "2017-06": 2.7, "2019-06": 0.6, "2020-06": -4.0, "2021-06": 3.5,
       "2022-06": 1.8, "2023-06": 0.0, "2024-06": -0.2, "2025-06": 0.2, "2026-06": 1.0}


def generate_panel(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = pd.period_range(START, END, freq="M")
    T = len(months)
    o0 = months[0].ordinal
    idx = lambda s: pd.Period(s, "M").ordinal - o0
    interp = lambda a: np.interp(np.arange(T), [idx(k) for k in a], list(a.values()))

    def smooth_noise(sd, rho=0.95, n=T):
        e = np.zeros(n)
        for i in range(1, n):
            e[i] = rho * e[i - 1] + rng.normal(0, sd)
        return e

    rate = interp(MORTGAGE) + smooth_noise(0.02)
    infl = interp(INFLATION) + smooth_noise(0.04)
    unemp = interp(UNEMP) + smooth_noise(0.03)
    gdp = interp(GDP) + smooth_noise(0.08)
    infl_l6 = np.r_[np.repeat(infl[0], 6), infl[:-6]]
    rate_l6 = np.r_[np.repeat(rate[0], 6), rate[:-6]]
    rate_l3 = np.r_[np.repeat(rate[0], 3), rate[:-3]]
    inc_g = np.clip(2.0 + 0.35 * (infl_l6 - 1.5), 0.5, 5.0)

    rows_meta = [(c, *d) for c, ds in DISTRICTS.items() for d in ds]
    D = len(rows_meta)
    city_arr = np.array([m[0] for m in rows_meta])
    mult = np.array([m[2] for m in rows_meta])
    pop_base = np.array([m[3] for m in rows_meta])
    inc_idx = np.array([m[4] for m in rows_meta], float)
    transit = np.array([m[5] for m in rows_meta], float)
    central = np.array([m[6] for m in rows_meta])
    names = [m[1] for m in rows_meta]
    cities = list(DISTRICTS)
    city_id = np.array([cities.index(c) for c in city_arr])

    # -- district-level exogenous series -------------------------------------------------
    years = months.year.values
    pop_shock = {2015: 0.5, 2016: 0.2, 2020: -0.5, 2021: -0.3, 2022: 1.2, 2023: 0.4}
    pop_g = np.zeros((T, D))
    for y in np.unique(years):
        pop_g[years == y] = pop_base + pop_shock.get(y, 0.0) + rng.normal(0, 0.2, D)

    pipe_level = np.array([CITY[c]["pipe"] for c in city_arr]) * np.where(central == 1, 0.6, 1.3)
    pipe_level = pipe_level * rng.lognormal(0, 0.3, D)
    yrs = np.arange(2013, 2027)
    pipe_y = np.zeros((len(yrs), D)); pipe_y[0] = pipe_level
    for i in range(1, len(yrs)):
        pipe_y[i] = np.clip(0.6 * pipe_y[i - 1] + 0.4 * pipe_level + rng.normal(0, 1.0, D), 0.5, None)
    mid = np.array([(pd.Period(f"{y}-07", "M").ordinal - o0) for y in yrs])
    pipe_full = np.column_stack([np.interp(np.arange(-12, T), mid, pipe_y[:, d]) for d in range(D)])
    pipe = pipe_full[12:]                                  # pipeline known at month t
    pipe_city_mean = np.array([CITY[c]["pipe"] for c in city_arr]) * np.where(central == 1, 0.6, 1.3)

    open_idx = np.full(D, np.nan)
    for d in range(D):
        k = (city_arr[d], names[d])
        if k in TRANSIT_OPENINGS:
            open_idx[d] = idx(TRANSIT_OPENINGS[k])
    m2open = open_idx[None, :] - np.arange(T)[:, None]     # >0 before opening, <0 after
    gauss = np.where(np.isnan(m2open), 0.0, np.exp(-(((m2open + 6) / 18.0) ** 2)))

    reg = np.zeros(T); reg_shock = np.zeros(T)
    reg[idx("2020-02"):idx("2021-03") + 1] = 1
    reg_shock[idx("2020-02"):idx("2021-03") + 1] = -0.0007
    reg_shock[idx("2021-04"):idx("2021-09") + 1] = 0.0010
    covid = np.zeros(T); covid[idx("2020-03"):idx("2021-06") + 1] = 1
    cov_shock = np.zeros(T)
    cov_shock[idx("2020-04"):idx("2021-03") + 1] = -0.0003
    cov_shock[idx("2021-04"):idx("2021-12") + 1] = 0.0003
    is_berlin = (city_arr == "Berlin").astype(float)

    # -- latent dynamics ------------------------------------------------------------------
    mu_r_city = np.array([CITY[c]["mu_r"] for c in city_arr])
    mu_p_city = np.array([CITY[c]["mu_p"] for c in city_arr])
    phi_r, phi_p = 0.88, 0.85
    lr = np.zeros((T, D)); lp = np.zeros((T, D))
    lr[0] = np.log(np.array([CITY[c]["rent"] for c in city_arr]) * mult)
    lp[0] = np.log(np.array([CITY[c]["price"] for c in city_arr]) * mult ** 1.25)
    gr = np.full(D, 0.0030); gp = np.full(D, 0.0035)
    common_r = rng.normal(0, 0.0008, (T, 3)); common_p = rng.normal(0, 0.0012, (T, 3))
    for t in range(1, T):
        drate3 = rate[t] - rate_l3[t]
        mu_r = (0.0030 + 0.00028 * pop_g[t] + 0.0002 * (infl_l6[t] - 2) + 0.0003 * (rate_l6[t] - 1.0)
                + mu_r_city + 0.0005 * gauss[t] - 0.0002 * (pipe_full[t] - pipe_city_mean))
        mu_p = (0.0042 + 0.00035 * pop_g[t] + mu_p_city + 0.0008 * gauss[t]
                - 0.0001 * (pipe_full[t] - pipe_city_mean))
        gr = (phi_r * gr + (1 - phi_r) * mu_r + reg_shock[t] * is_berlin + cov_shock[t] * central
              + common_r[t, city_id] + rng.normal(0, 0.0010, D))
        gp = (phi_p * gp + (1 - phi_p) * mu_p - 0.0040 * drate3
              + common_p[t, city_id] + rng.normal(0, 0.0014, D))
        lr[t] = lr[t - 1] + gr
        lp[t] = lp[t - 1] + gp

    rent_obs = np.exp(lr + rng.normal(0, 0.008, (T, D)))
    price_obs = np.exp(lp + rng.normal(0, 0.010, (T, D)))

    unemp_city = np.column_stack([unemp + CITY[c]["unemp_off"] + smooth_noise(0.03) for c in cities])
    inc_level = (38000 * inc_idx[None, :] / 100) * np.cumprod(1 + inc_g / 1200)[:, None]

    recs = []
    for d in range(D):
        recs.append(pd.DataFrame({
            "month": months.to_timestamp(), "city": city_arr[d], "district": names[d],
            "rent_eur_m2": rent_obs[:, d], "price_eur_m2": price_obs[:, d],
            "mortgage_rate": rate, "inflation": infl, "gdp_growth": gdp,
            "unemployment": unemp_city[:, city_id[d]], "income_growth_yoy": inc_g,
            "income_level": inc_level[:, d], "pop_growth_yoy": pop_g[:, d],
            "transit_score": transit[d], "months_to_transit_opening": m2open[:, d],
            "dev_pipeline_per_1000": pipe[:, d], "central": central[d],
            "rent_regulation": reg * is_berlin[d], "covid_period": covid,
        }))
    return pd.concat(recs, ignore_index=True)


if __name__ == "__main__":
    df = generate_panel()
    df.to_csv("data/housing_panel_synthetic.csv", index=False)
    print(df.shape)
