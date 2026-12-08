from __future__ import annotations
from package_paths import data_root, output_root

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def find_data_dir() -> Path:
    return data_root()

DATA_DIR = data_root()
OUT_DIR = output_root() / "109_external_modis_postprocess"
MODIS_DIR = DATA_DIR / "108_external_icos_modis_state"
CRO6_MODIS_FEATURES = DATA_DIR / "89_cro6_modis_thermal_vegetation_state" / "simstrong_with_modis_thermal_vegetation_features.csv"

EXTERNAL = {
    "FR-Aur": {
        "site_id": "FR-Aur",
        "path": DATA_DIR / "104_icos_four_site_external_validation" / "fr_aur_external_predictions.csv",
        "base_cols": ["H_PMOST_RADS", "H_direct_path", "H_residual_path"],
    },
    "FR-EM2": {
        "site_id": "FR-EM2",
        "path": DATA_DIR / "105_fr_em2_archive_height_experiments" / "fr_em2_archive_dynamic_asof_predictions.csv",
        "base_cols": ["H_PMOST_RADS", "H_direct_path", "H_residual_path"],
    },
    "DE-RuS": {
        "site_id": "DE-RuS",
        "path": DATA_DIR / "103_icos_de_rus_external_validation" / "de_rus_external_validation_predictions.csv",
        "base_cols": ["H_PMOST_RADS", "H_direct_path", "H_residual_path"],
    },
}


def rmse(y, p) -> float:
    return float(np.sqrt(mean_squared_error(y, p)))


def metrics(y, pred) -> dict:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    ok = np.isfinite(y) & np.isfinite(pred)
    y = y[ok]
    pred = pred[ok]
    return {
        "n": int(len(y)),
        "R2": float(r2_score(y, pred)),
        "RMSE": rmse(y, pred),
        "MAE": float(mean_absolute_error(y, pred)),
        "Bias": float(np.mean(pred - y)),
    }


def daily_interp(path: Path, prefix: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["calendar_date"] = pd.to_datetime(df["calendar_date"])
    val_cols = [c for c in df.columns if c.startswith(prefix)]
    parts = []
    for site, g in df.groupby("site_id"):
        g = g.sort_values("calendar_date").set_index("calendar_date")
        idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
        gd = g[val_cols].reindex(idx).interpolate("time", limit=32, limit_direction="both")
        gd["site_id"] = site
        gd["date"] = gd.index.normalize()
        parts.append(gd.reset_index(drop=True))
    return pd.concat(parts, ignore_index=True)


def add_site_distribution(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c not in out:
            continue
        out[f"{c}_site_pct"] = out.groupby("site_id")[c].rank(pct=True)
        med = out.groupby("site_id")[c].transform("median")
        q25 = out.groupby("site_id")[c].transform(lambda x: x.quantile(0.25))
        q75 = out.groupby("site_id")[c].transform(lambda x: x.quantile(0.75))
        out[f"{c}_site_z"] = (out[c] - med) / (q75 - q25).replace(0, np.nan)
    return out


def build_external_modis() -> pd.DataFrame:
    mod13 = daily_interp(MODIS_DIR / "external_icos_mod13q1_point_timeseries.csv", "mod13_")
    mod11 = daily_interp(MODIS_DIR / "external_icos_mod11a2_point_timeseries.csv", "mod11_")
    mod = mod13.merge(mod11, on=["site_id", "date"], how="outer")
    parts = []
    for label, cfg in EXTERNAL.items():
        pred = pd.read_csv(cfg["path"])
        pred["timestamp"] = pd.to_datetime(pred["timestamp"], errors="coerce")
        pred["date"] = pred["timestamp"].dt.normalize()
        pred["site_id"] = cfg["site_id"]
        merged = pred.merge(mod, on=["site_id", "date"], how="left")
        parts.append(merged)
    df = pd.concat(parts, ignore_index=True)
    if "mod11_lst_day_1km" in df.columns and "TA_F_MDS" in df.columns:
        df["mod11_lst_day_minus_ta"] = df["mod11_lst_day_1km"] - df["TA_F_MDS"]
        df["mod11_lst_night_minus_ta"] = df["mod11_lst_night_1km"] - df["TA_F_MDS"]
    if {"mod11_lst_day_1km", "mod13_ndvi"}.issubset(df.columns):
        df["modis_lst_day_x_ndvi"] = df["mod11_lst_day_1km"] * df["mod13_ndvi"]
    if {"mod11_lst_diurnal_range", "mod13_nirv"}.issubset(df.columns):
        df["modis_dtr_x_nirv"] = df["mod11_lst_diurnal_range"] * df["mod13_nirv"]
    dist_cols = [
        "mod11_lst_day_1km",
        "mod11_lst_night_1km",
        "mod11_lst_diurnal_range",
        "mod11_lst_day_minus_ta",
        "mod13_ndvi",
        "mod13_evi",
        "mod13_nirv",
    ]
    return add_site_distribution(df, dist_cols)


def model() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="regression",
        n_estimators=520,
        learning_rate=0.03,
        num_leaves=24,
        min_data_in_leaf=140,
        feature_fraction=0.84,
        bagging_fraction=0.84,
        bagging_freq=1,
        lambda_l1=0.45,
        lambda_l2=3.5,
        verbosity=-1,
        seed=20260708,
        num_threads=8,
    )


def site_macro(df: pd.DataFrame, pred: str) -> float:
    return float(np.mean([r2_score(g["H_F_MDS"], g[pred]) for _, g in df.groupby("site_id")]))


def choose_shrinkage_cv(train: pd.DataFrame, feature_cols: list[str]) -> tuple[float, float]:
    shrinkages = [0.0, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.35, 0.5, 0.75, 1.0]
    parts = []
    for site in sorted(train["site_id"].unique()):
        tr = train.loc[train["site_id"] != site].copy()
        te = train.loc[train["site_id"] == site].copy()
        m = model()
        m.fit(tr[feature_cols], tr["base_error"])
        te["corr_hat"] = m.predict(te[feature_cols])
        parts.append(te[["site_id", "H_F_MDS", "H_pred", "corr_hat"]])
    oof = pd.concat(parts, ignore_index=True)
    best = (0.0, -np.inf)
    for s in shrinkages:
        oof["tmp"] = oof["H_pred"] + s * oof["corr_hat"]
        score = site_macro(oof, "tmp")
        if score > best[1]:
            best = (s, score)
    return best


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(CRO6_MODIS_FEATURES)
    external = build_external_modis()
    feature_cols = [
        c
        for c in train.columns
        if (c.startswith("mod11_") or c.startswith("mod13_") or c.startswith("modis_"))
        and pd.api.types.is_numeric_dtype(train[c])
    ]
    train[feature_cols] = train[feature_cols].replace([np.inf, -np.inf], np.nan)
    external[feature_cols] = external.reindex(columns=feature_cols).replace([np.inf, -np.inf], np.nan)
    for c in feature_cols:
        train[c] = train[c].fillna(train.groupby("site_id")[c].transform("median")).fillna(train[c].median())
        external[c] = external[c].fillna(external.groupby("site_id")[c].transform("median")).fillna(train[c].median())
    train["base_error"] = train["H_F_MDS"] - train["H_pred"]

    s_cv, inner_macro = choose_shrinkage_cv(train, feature_cols)
    print("selected shrinkage", s_cv, "inner_macro", inner_macro)
    m = model()
    m.fit(train[feature_cols], train["base_error"])
    external["modis_corr_hat"] = m.predict(external[feature_cols])

    rows = []
    pred_parts = []
    shrinkage_grid = [s_cv, 0.0, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.35, 0.5, 0.75, 1.0]
    for label, cfg in EXTERNAL.items():
        g = external.loc[external["site_id"].eq(cfg["site_id"])].copy()
        if label == "FR-EM2":
            g = g.assign(report_station="FR-EM2_dynamic_height")
        else:
            g = g.assign(report_station=label)
        for base_col in cfg["base_cols"]:
            if base_col not in g.columns:
                continue
            rows.append({"station": g["report_station"].iloc[0], "base_col": base_col, "method": "base", "shrinkage": 0.0, **metrics(g["H_F_MDS"], g[base_col])})
            for s in shrinkage_grid:
                pred_col = f"{base_col}_modis_s{s:g}".replace(".", "p")
                g[pred_col] = g[base_col] + s * g["modis_corr_hat"]
                rows.append({"station": g["report_station"].iloc[0], "base_col": base_col, "method": "modis_postprocess", "shrinkage": float(s), **metrics(g["H_F_MDS"], g[pred_col])})
            # Oracle shrinkage is diagnostic only: it uses target H for selection, not valid for deployment.
            best = None
            for s in shrinkage_grid:
                pred = g[base_col] + s * g["modis_corr_hat"]
                r2 = r2_score(g["H_F_MDS"], pred)
                if best is None or r2 > best[0]:
                    best = (r2, s, pred)
            rows.append({"station": g["report_station"].iloc[0], "base_col": base_col, "method": "oracle_shrinkage_diagnostic", "shrinkage": float(best[1]), **metrics(g["H_F_MDS"], best[2])})
        pred_parts.append(g)
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(OUT_DIR / "external_modis_postprocess_metrics.csv", index=False)
    pd.concat(pred_parts, ignore_index=True).to_csv(OUT_DIR / "external_modis_postprocess_predictions.csv", index=False)
    summary = metrics_df.sort_values(["station", "R2"], ascending=[True, False]).groupby("station").head(12)
    summary.to_csv(OUT_DIR / "external_modis_postprocess_top_by_station.csv", index=False)
    print(summary.to_string(index=False))
    print("out_dir", OUT_DIR)


if __name__ == "__main__":
    main()
