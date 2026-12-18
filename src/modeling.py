"""Models, time-aware cross-validation, metrics."""
import numpy as np
import pandas as pd
from itertools import product
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
GRIDS = {
    "Ridge": {"alpha": [0.1, 1, 10, 100]},
    "RandomForest": {"min_samples_leaf": [5, 20], "max_features": [0.33, 0.6]},
    "GradientBoosting": {"max_depth": [3, 5], "learning_rate": [0.03, 0.08], "max_iter": [150, 350]},
}


def make_model(name, **p):
    if name == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(**p))
    if name == "RandomForest":
        return RandomForestRegressor(n_estimators=250, n_jobs=-1, random_state=SEED, **p)
    if name == "GradientBoosting":
        return HistGradientBoostingRegressor(min_samples_leaf=30, l2_regularization=1.0, random_state=SEED, **p)
    raise ValueError(name)


def make_quantile(q, **p):
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, min_samples_leaf=30,
                                         l2_regularization=1.0, random_state=SEED, **p)


def metrics(y_true, y_pred, level0=None):
    err = y_pred - y_true
    out = {"MAE_logpts": float(np.mean(np.abs(err))), "RMSE_logpts": float(np.sqrt(np.mean(err ** 2))),
           "R2": float(1 - np.sum(err ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))}
    if level0 is not None:                                  # level0 = smoothed log level at t
        act, prd = np.exp(level0 + y_true), np.exp(level0 + y_pred)
        out["MAE_level"] = float(np.mean(np.abs(prd - act)))
        out["MAPE_pct"] = float(np.mean(np.abs(prd - act) / act) * 100)
    return out


def rolling_origin_folds(df, val_starts, horizon=12):
    """Expanding-window folds. Training origins end 13 months before validation starts so that
    every training TARGET is realised before the first validation origin (no look-ahead)."""
    folds = []
    for v in val_starts:
        v = pd.Timestamp(v)
        tr_end = v - pd.DateOffset(months=horizon + 1)
        va_end = v + pd.DateOffset(months=horizon - 1)
        folds.append((df["month"] <= tr_end, (df["month"] >= v) & (df["month"] <= va_end)))
    return folds


def grid_search(name, df, feats, target, folds):
    rows = []
    keys = list(GRIDS[name])
    for vals in product(*[GRIDS[name][k] for k in keys]):
        p = dict(zip(keys, vals)); maes = []
        for tr, va in folds:
            m = make_model(name, **p).fit(df.loc[tr, feats], df.loc[tr, target])
            maes.append(np.mean(np.abs(m.predict(df.loc[va, feats]) - df.loc[va, target])))
        rows.append({"model": name, "params": str(p), "cv_mae": float(np.mean(maes)), **{"_p": p}})
    best = min(rows, key=lambda r: r["cv_mae"])
    return best["_p"], pd.DataFrame(rows).drop(columns="_p")


def cv_residuals(df, feats, ycol, params, val_starts):
    """Out-of-sample residuals of the boosted model from rolling-origin folds (used for calibrated intervals)."""
    out = []
    for tr, va in rolling_origin_folds(df, val_starts):
        m = make_model("GradientBoosting", **params).fit(df.loc[tr, feats], df.loc[tr, ycol])
        out.append(df.loc[va, ycol].values - m.predict(df.loc[va, feats]))
    return np.concatenate(out)


def cross_sectional_metrics(t, ycol, pred):
    """Skill at ranking districts WITHIN a city-month (removes city-wide timing shocks)."""
    from scipy.stats import spearmanr
    d = t[["city", "month"]].copy(); d["y"] = t[ycol].values; d["p"] = pred
    d["yc"] = d["y"] - d.groupby(["city", "month"])["y"].transform("mean")
    d["pc"] = d["p"] - d.groupby(["city", "month"])["p"].transform("mean")
    rho = spearmanr(d["yc"], d["pc"])[0] if d["pc"].std() > 0 else np.nan
    return {"XS_spearman": float(rho), "XS_R2": float(1 - ((d.yc - d.pc) ** 2).sum() / (d.yc ** 2).sum())}
