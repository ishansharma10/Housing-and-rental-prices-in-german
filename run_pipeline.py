"""End-to-end pipeline: data -> features -> CV -> test evaluation -> forecast -> scenarios -> figures."""
import json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import permutation_importance

sys.path.insert(0, "src")
from data_generation import generate_panel
from features import build_features, FEATURES
from modeling import (make_model, make_quantile, metrics, rolling_origin_folds, grid_search,
                      cv_residuals, cross_sectional_metrics)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
FIG, RES = Path("figures"), Path("results")
TARGETS = {"rent": "rent_target", "price": "price_target"}
LABEL = {"rent": "Asking rent (EUR/m2/month)", "price": "Purchase price (EUR/m2)"}
CITY_COL = {"Berlin": "#d62728", "Munich": "#1f77b4", "Frankfurt": "#2ca02c"}

TEST_START, TEST_END = pd.Timestamp("2024-07-01"), pd.Timestamp("2025-06-01")
TRAIN_END = pd.Timestamp("2023-06-01")       # last train target = 2024-06, before first test origin
FINAL_ORIGIN = pd.Timestamp("2026-06-01")

# ---------------------------------------------------------------- data
panel = generate_panel(seed=42)
panel.to_csv("data/housing_panel_synthetic.csv", index=False)
df = build_features(panel)
usable = df.dropna(subset=FEATURES).copy()
labeled = usable.dropna(subset=["rent_target", "price_target"])
train = labeled[labeled["month"] <= TRAIN_END]
test = labeled[(labeled["month"] >= TEST_START) & (labeled["month"] <= TEST_END)]
forecast_rows = usable[usable["month"] == FINAL_ORIGIN].copy()
print(f"train {len(train)} | test {len(test)} | forecast origin rows {len(forecast_rows)}")
folds = rolling_origin_folds(train, ["2020-07-01", "2021-07-01", "2022-07-01"])

# ---------------------------------------------------------------- Fig 1/2: EDA
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
for a, col in zip(ax, ["rent_eur_m2", "price_eur_m2"]):
    p = panel.pivot_table(index="month", columns="city", values=col)
    for c in p: a.plot(p.index, p[c], label=c, color=CITY_COL[c], lw=2)
    a.axvspan(pd.Timestamp("2022-03-01"), pd.Timestamp("2023-12-01"), color="grey", alpha=.15)
    a.set_title(("Mean asking rent" if "rent" in col else "Mean purchase price") + " by city (synthetic)")
    a.set_ylabel("EUR/m2 (per month for rent)" if "rent" in col else "EUR/m2"); a.legend()
fig.text(.5, -.02, "Grey band = rate-shock period 2022-23", ha="center", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig1_levels.png", dpi=160, bbox_inches="tight"); plt.close(fig)

macro = panel[panel.city == "Berlin"].drop_duplicates("month").set_index("month")
fig, ax = plt.subplots(1, 4, figsize=(15, 3.2))
for a, (c, t) in zip(ax, [("mortgage_rate", "Mortgage rate (%)"), ("inflation", "Inflation (%)"),
                          ("gdp_growth", "GDP growth (% yoy)"), ("income_growth_yoy", "Income growth (% yoy)")]):
    a.plot(macro.index, macro[c], color="#444"); a.set_title(t, fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig2_macro.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- models
results, cv_all, best_params, preds_store = [], [], {}, {}
for tgt, ycol in TARGETS.items():
    trg = train.copy(); y_tr = trg[ycol]
    yte = test[ycol].values; lvl = test[f"{tgt}_level"].values
    # baselines
    base = {"Baseline: last-12m trend": test[f"{tgt}_g12"].values,
            "Baseline: train mean": np.full(len(test), y_tr.mean())}
    for name, pr in base.items():
        results.append({"target": tgt, "model": name, **metrics(yte, pr, lvl), **cross_sectional_metrics(test, ycol, pr)}); preds_store[(tgt, name)] = pr
    for name in ["Ridge", "RandomForest", "GradientBoosting"]:
        p, cv = grid_search(name, train, FEATURES, ycol, folds)
        cv["target"] = tgt; cv_all.append(cv); best_params[(tgt, name)] = p
        m = make_model(name, **p).fit(train[FEATURES], y_tr)
        pr = m.predict(test[FEATURES]); preds_store[(tgt, name)] = pr
        results.append({"target": tgt, "model": name, "best_params": str(p), **metrics(yte, pr, lvl), **cross_sectional_metrics(test, ycol, pr)})
        print(tgt, name, p, round(results[-1]["MAE_logpts"], 4))

res = pd.DataFrame(results); res.to_csv(RES / "test_metrics.csv", index=False)
pd.concat(cv_all).to_csv(RES / "cv_results.csv", index=False)

# ---------------------------------------------------------------- Fig 3: model comparison
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
order = ["Baseline: train mean", "Baseline: last-12m trend", "Ridge", "RandomForest", "GradientBoosting"]
for a, tgt in zip(ax, TARGETS):
    r = res[res.target == tgt].set_index("model").loc[order]
    a.barh(order, r["MAE_logpts"] * 100, color=["#bbb", "#bbb", "#6baed6", "#6baed6", "#08519c"])
    for i, v in enumerate(r["MAE_logpts"] * 100): a.text(v + .05, i, f"{v:.2f}", va="center")
    a.set_title(f"{tgt.capitalize()}: test MAE of 12-month growth (pct-pts)"); a.invert_yaxis()
fig.tight_layout(); fig.savefig(FIG / "fig3_model_comparison.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Fig 4: predicted vs actual (best model per target)
best_model = {}
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for a, tgt in zip(ax, TARGETS):
    r = res[(res.target == tgt) & res.model.isin(["Ridge", "RandomForest", "GradientBoosting"])]
    bm = r.loc[r["MAE_logpts"].idxmin(), "model"]; best_model[tgt] = bm
    pr = preds_store[(tgt, bm)] * 100; ac = test[TARGETS[tgt]].values * 100
    for c in CITY_COL:
        mk = (test["city"] == c).values; a.scatter(ac[mk], pr[mk], s=14, alpha=.6, color=CITY_COL[c], label=c)
    lim = [min(ac.min(), pr.min()) - 1, max(ac.max(), pr.max()) + 1]; a.plot(lim, lim, "k--", lw=1)
    a.set_xlabel("Actual 12m growth (%)"); a.set_ylabel("Predicted 12m growth (%)")
    a.set_title(f"{tgt.capitalize()} - {bm} (test origins Jul-2024..Jun-2025)"); a.legend()
fig.tight_layout(); fig.savefig(FIG / "fig4_pred_vs_actual.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# per-city test errors for best models
rows = []
for tgt in TARGETS:
    pr = preds_store[(tgt, best_model[tgt])]
    for c in CITY_COL:
        mk = (test["city"] == c).values
        rows.append({"target": tgt, "city": c, **metrics(test[TARGETS[tgt]].values[mk], pr[mk], test[f"{tgt}_level"].values[mk])})
pd.DataFrame(rows).to_csv(RES / "test_metrics_by_city.csv", index=False)

# ---------------------------------------------------------------- uncertainty + importance + forecast
imp_all, fc_all, scen_rows, cover = [], [], [], {}
gb_best = lambda tgt: best_params[(tgt, "GradientBoosting")]
fig_imp, axi = plt.subplots(1, 2, figsize=(13, 5.2))
for a, (tgt, ycol) in zip(axi, TARGETS.items()):
    # (a) prediction intervals: (i) quantile GBMs, (ii) point forecast + empirical quantiles of rolling-origin CV residuals
    q = {k: make_quantile(k, **gb_best(tgt)).fit(train[FEATURES], train[ycol]) for k in (0.1, 0.9)}
    lo, hi = q[0.1].predict(test[FEATURES]), q[0.9].predict(test[FEATURES])
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    pt = make_model("GradientBoosting", **gb_best(tgt)).fit(train[FEATURES], train[ycol]).predict(test[FEATURES])
    rs = cv_residuals(train, FEATURES, ycol, gb_best(tgt), ["2020-07-01", "2021-07-01", "2022-07-01"])
    clo, chi = pt + np.quantile(rs, 0.1), pt + np.quantile(rs, 0.9)
    cover[tgt] = {"quantile_gbm_coverage": float(np.mean((test[ycol] >= lo) & (test[ycol] <= hi))),
                  "quantile_gbm_width_pctpts": float(np.mean(hi - lo) * 100),
                  "cv_residual_coverage": float(np.mean((test[ycol] >= clo) & (test[ycol] <= chi))),
                  "cv_residual_width_pctpts": float(np.mean(chi - clo) * 100)}
    # (b) permutation importance (test set, best-GB model)
    mdl = make_model("GradientBoosting", **gb_best(tgt)).fit(train[FEATURES], train[ycol])
    pi = permutation_importance(mdl, test[FEATURES], test[ycol], n_repeats=15, random_state=0,
                                scoring="neg_mean_absolute_error")
    imp = pd.DataFrame({"feature": FEATURES, "importance": pi.importances_mean * 100, "sd": pi.importances_std * 100})
    imp["target"] = tgt; imp_all.append(imp)
    top = imp.nlargest(12, "importance").iloc[::-1]
    a.barh(top["feature"], top["importance"], xerr=top["sd"], color="#08519c")
    a.set_title(f"{tgt.capitalize()}: permutation importance (rise in MAE, pct-pts)")
    # (c) final refit on ALL labelled origins -> forecast from Jun-2026
    fin_X, fin_y = labeled[FEATURES], labeled[ycol]
    fm = make_model("GradientBoosting", **gb_best(tgt)).fit(fin_X, fin_y)
    F = forecast_rows
    g_hat = fm.predict(F[FEATURES])
    rs_f = cv_residuals(labeled, FEATURES, ycol, gb_best(tgt), ["2022-07-01", "2023-07-01", "2024-07-01"])
    g_lo, g_hi = g_hat + np.quantile(rs_f, 0.1), g_hat + np.quantile(rs_f, 0.9)
    cur = np.exp(F[f"{tgt}_level"].values)
    fc = pd.DataFrame({"target": tgt, "city": F["city"].values, "district": F["district"].values,
                       "current_level": cur, "forecast_Jun2027": cur * np.exp(g_hat),
                       "growth_pct": (np.exp(g_hat) - 1) * 100, "growth_lo10_pct": (np.exp(g_lo) - 1) * 100,
                       "growth_hi90_pct": (np.exp(g_hi) - 1) * 100})
    fc_all.append(fc)
    # (d) what-if scenarios (stylised sensitivity analysis on the final model)
    scen = {"Baseline": {}, "Mortgage rate +1pp": {"mortgage_rate": 1, "d_rate_6": 1, "d_rate_12": 1},
            "Mortgage rate -1pp": {"mortgage_rate": -1, "d_rate_6": -1, "d_rate_12": -1},
            "Housing pipeline +50%": {"dev_pipeline_per_1000": "x1.5"}}
    for sname, ch in scen.items():
        X = F[FEATURES].copy()
        for k, v in ch.items(): X[k] = X[k] * 1.5 if v == "x1.5" else X[k] + v
        gs = (np.exp(fm.predict(X)) - 1) * 100
        for c in CITY_COL:
            scen_rows.append({"target": tgt, "scenario": sname, "city": c, "mean_growth_pct": float(gs[(F["city"] == c).values].mean())})
fig_imp.tight_layout(); fig_imp.savefig(FIG / "fig5_importance.png", dpi=160, bbox_inches="tight"); plt.close(fig_imp)
pd.concat(imp_all).to_csv(RES / "feature_importance.csv", index=False)
fc_all = pd.concat(fc_all); fc_all.to_csv(RES / "forecast_Jun2027.csv", index=False)
scen_df = pd.DataFrame(scen_rows); scen_df.to_csv(RES / "scenarios.csv", index=False)

# ---------------------------------------------------------------- Fig 6/7: district forecasts
for tgt in TARGETS:
    f = fc_all[fc_all.target == tgt].copy()
    f["order"] = f["city"].map({"Berlin": 0, "Munich": 1, "Frankfurt": 2}); f = f.sort_values(["order", "growth_pct"], ascending=[True, True]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 11))
    ax.barh(f["district"] + " (" + f["city"].str[:3] + ")", f["growth_pct"], color=f["city"].map(CITY_COL), alpha=.85)
    ax.errorbar(f["growth_pct"], np.arange(len(f)), xerr=[f["growth_pct"] - f["growth_lo10_pct"], f["growth_hi90_pct"] - f["growth_pct"]],
                fmt="none", ecolor="k", capsize=2, lw=1)
    ax.axvline(0, color="k", lw=.8); ax.set_xlabel("Expected growth Jun-2026 -> Jun-2027 (%), bars: 10-90% interval")
    ax.set_title(f"{tgt.capitalize()} forecast by district (synthetic data)")
    fig.tight_layout(); fig.savefig(FIG / f"fig6_forecast_{tgt}.png", dpi=160, bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a, tgt in zip(ax, TARGETS):
    s = scen_df[scen_df.target == tgt].pivot(index="city", columns="scenario", values="mean_growth_pct")[["Mortgage rate -1pp", "Baseline", "Mortgage rate +1pp", "Housing pipeline +50%"]]
    s.plot.bar(ax=a, rot=0, width=.8); a.set_ylabel("Mean 12m growth (%)"); a.set_title(f"{tgt.capitalize()}: scenario sensitivity"); a.set_xlabel("")
fig.tight_layout(); fig.savefig(FIG / "fig8_scenarios.png", dpi=160, bbox_inches="tight"); plt.close(fig)

summary = {"n_train": len(train), "n_test": len(test), "n_districts": int(panel.district.nunique()),
           "n_months": int(panel.month.nunique()), "best_model": best_model, "coverage": cover,
           "best_params": {f"{k[0]}|{k[1]}": v for k, v in best_params.items()}}
json.dump(summary, open(RES / "run_summary.json", "w"), indent=2)
print(res.round(4).to_string()); print(json.dumps(cover, indent=1))
