# -*- coding: utf-8 -*-
"""Focused strong similarity-weighted multi-regime experts for CRO-6."""

from __future__ import annotations
from package_paths import data_root, output_root

import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


DATA_ROOT = data_root()
CONFIG_PATH = DATA_ROOT / "23_cro6_zero_ec_dataset" / "loso_residual_model_config_cro6_core_v2.json"
OUT_DIR = output_root() / "62_cro6_similarity_weighted_multi_regime_strong"
STATE_COLS = ["SW_IN_F", "available_energy", "USTAR", "TA_F_MDS", "T_rad_minus_TA", "H_PMOST_iterative", "HEIGHTC_m"]


def metric(obs, pred):
    obs = np.asarray(obs, dtype=float); pred = np.asarray(pred, dtype=float)
    err = pred - obs; sst = np.sum((obs - obs.mean()) ** 2)
    return {"n": int(obs.size), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mae": float(np.mean(np.abs(err))), "bias": float(err.mean()),
            "r2": float(1 - np.sum(err ** 2) / sst) if sst > 0 else np.nan}


def load_data():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    obs = cfg["target"]["observed_h"]; base = cfg["target"]["physical_baseline"]; res = cfg["target"]["residual"]
    features = list(cfg["features"])
    state = [c for c in STATE_COLS if c in features]
    cols = list(dict.fromkeys(["site_id", "TIMESTAMP_START", obs, base, res, *features, *state]))
    df = pd.read_csv(cfg["input_file"], usecols=cols)
    num = list(dict.fromkeys([obs, base, res, *features, *state]))
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    df = df[np.isfinite(df[num].to_numpy(float)).all(axis=1)].copy()
    return cfg, df, features, state


def params(seed):
    return dict(n_estimators=430, learning_rate=0.05, num_leaves=31,
                min_child_samples=70, subsample=0.85, colsample_bytree=0.85,
                reg_lambda=8.0, objective="regression", random_state=seed,
                n_jobs=-1, verbose=-1)


def regimes(df, sw_thr):
    return np.digitize(df["SW_IN_F"].to_numpy(float), sw_thr) * 2 + (df["T_rad_minus_TA"].to_numpy(float) > 0).astype(int)


def sim_weights(train_df, target_df, state_cols, gamma, min_w, max_w):
    vals = {}
    for site, g in train_df.groupby("site_id"):
        v = []
        for c in state_cols:
            x = g[c].to_numpy(float)
            v += [np.nanmean(x), np.nanstd(x), np.nanquantile(x, 0.1), np.nanquantile(x, 0.5), np.nanquantile(x, 0.9)]
        vals[site] = np.array(v)
    tv = []
    for c in state_cols:
        x = target_df[c].to_numpy(float)
        tv += [np.nanmean(x), np.nanstd(x), np.nanquantile(x, 0.1), np.nanquantile(x, 0.5), np.nanquantile(x, 0.9)]
    tv = np.array(tv)
    mat = np.vstack(list(vals.values()) + [tv])
    mu = np.nanmean(mat, axis=0); sd = np.nanstd(mat, axis=0); sd[sd == 0] = 1
    tz = (tv - mu) / sd
    out = {}
    for site, v in vals.items():
        d = np.sqrt(np.nanmean(((v - mu) / sd - tz) ** 2))
        out[site] = np.exp(-gamma * d)
    mean = np.mean(list(out.values()))
    return {k: float(np.clip(v / mean, min_w, max_w)) for k, v in out.items()}


def fit_pred(train_df, test_df, features, target, add_base, weights, seed):
    sw_thr = np.nanquantile(train_df["SW_IN_F"], [1/3, 2/3])
    tr_reg = regimes(train_df, sw_thr)
    te_reg = regimes(test_df, sw_thr)
    site_w = train_df["site_id"].map(weights).to_numpy(float)
    pred = np.empty(len(test_df), dtype=float)
    for reg in sorted(np.unique(te_reg)):
        te = te_reg == reg
        tr = tr_reg == reg
        if tr.sum() < 3000:
            tr = np.ones(len(train_df), dtype=bool)
        model = LGBMRegressor(**params(seed + int(reg)))
        model.fit(train_df.loc[tr, features], train_df.loc[tr, target], sample_weight=site_w[tr])
        p = model.predict(test_df.loc[te, features])
        if add_base:
            p = test_df.loc[te, "H_PMOST_iterative"].to_numpy(float) + p
        pred[te] = p
    return pred


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg, df, features, state = load_data()
    obs = cfg["target"]["observed_h"]; res = cfg["target"]["residual"]
    rows = []; weight_rows = []
    settings = [
        (1.25, 0.35, 3.0),
        (1.5, 0.30, 3.5),
        (2.0, 0.25, 4.0),
        (2.5, 0.20, 5.0),
        (3.0, 0.15, 6.0),
    ]
    alphas = [0.10, 0.20, 0.25, 0.30, 0.35, 0.45]
    for gamma, min_w, max_w in settings:
        print("[setting]", gamma, min_w, max_w)
        for site in sorted(df["site_id"].unique()):
            train = df["site_id"] != site; test = ~train
            train_df = df.loc[train].copy(); test_df = df.loc[test].copy()
            w = sim_weights(train_df, test_df, state, gamma, min_w, max_w)
            for src, val in w.items():
                weight_rows.append({"heldout_site": site, "source_site": src, "gamma": gamma, "weight": val})
            pred_res = fit_pred(train_df, test_df, features, res, True, w, 20260741)
            pred_dir = fit_pred(train_df, test_df, features, obs, False, w, 20260751)
            for alpha in alphas:
                pred = alpha * pred_res + (1 - alpha) * pred_dir
                model = f"simstrong_g{gamma:.2f}_a{alpha:.2f}"
                m = metric(test_df[obs], pred)
                m.update({"site_id": site, "model": model, "gamma": gamma, "alpha_resid": alpha})
                rows.append(m)
            print(site, {k: round(v, 2) for k, v in w.items()})
        by_site = pd.DataFrame(rows)
        overall = by_site.groupby(["model", "gamma", "alpha_resid"]).agg(
            n=("n","sum"), rmse=("rmse","mean"), mae=("mae","mean"), bias=("bias","mean"), r2=("r2","mean")
        ).reset_index().sort_values(["r2","rmse"], ascending=[False, True])
        by_site.to_csv(OUT_DIR / "similarity_strong_metrics_by_site.csv", index=False)
        overall.to_csv(OUT_DIR / "similarity_strong_metrics_overall.csv", index=False)
        pd.DataFrame(weight_rows).to_csv(OUT_DIR / "source_similarity_weights.csv", index=False)
        print(overall.head(12).to_string(index=False))
    (OUT_DIR / "similarity_strong_report.md").write_text(
        "# Strong similarity-weighted multi-regime experts\n\n" + overall.head(40).to_markdown(index=False, floatfmt=".4f"),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
