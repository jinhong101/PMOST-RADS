from __future__ import annotations
from package_paths import data_root, output_root

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd


def find_data_dir() -> Path:
    return data_root()

DATA_DIR = data_root()
AGENT_DIR = Path(__file__).resolve().parent
OUT_DIR = output_root() / "123_external_highres_state_augmented_source_selection"
HIGHRES_DIR = DATA_DIR / "122_external_highres_state_features"
SOILWIND_SCRIPT = AGENT_DIR / "run_external_modis_soilwind_augmented_source_selection.py"
SIM_FILE = AGENT_DIR / "run_cro6_similarity_weighted_multi_regime_strong.py"
HIGHRES_MATCH_MODE = os.environ.get("PMOST_HIGHRES_MATCH_MODE", "exact").strip().lower()
HIGHRES_MAX_AGE_DAYS = int(os.environ.get("PMOST_HIGHRES_MAX_AGE_DAYS", "16"))


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


soilwind = import_module(SOILWIND_SCRIPT, "soilwind_augmented")
sim = import_module(SIM_FILE, "simstrong")

STRATEGIES = {
    "all_cro6": None,
    "europe_only": ["DE-Geb", "DE-Kli"],
    "us_only": ["US-CRT", "US-Ne1", "US-Ne2", "US-Ne3"],
    "no_mead": ["DE-Geb", "DE-Kli", "US-CRT"],
}


def require_highres_files() -> tuple[Path, Path]:
    train_file = HIGHRES_DIR / "train_cro6_highres_state_features_daily.csv"
    external_file = HIGHRES_DIR / "external_icos_highres_state_features_daily.csv"
    missing = [str(p) for p in [train_file, external_file] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "High-resolution state feature files are missing. "
            "Place AppEEARS CSV files under 121_external_highres_state_download_requests/raw_download_here/"
            "train_cro6 and external_icos, then run build_external_highres_state_features.py. Missing: "
            + "; ".join(missing)
        )
    return train_file, external_file


def clean_highres(df: pd.DataFrame, station_col: str = "station") -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.date
    out = out.dropna(subset=["date"])
    feature_cols = [c for c in out.columns if c.startswith("hr_")]
    numeric_features = []
    for c in feature_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if out[c].notna().sum() > 0:
            numeric_features.append(c)
    keep = [station_col, "date"] + numeric_features
    out = out[keep].drop_duplicates([station_col, "date"])
    return out, numeric_features


def attach_highres_to_train(train: pd.DataFrame, highres: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = train.copy()
    ts = pd.to_datetime(out["TIMESTAMP_START"].astype(str), format="%Y%m%d%H%M", errors="coerce")
    out["date"] = ts.dt.normalize()
    if HIGHRES_MATCH_MODE == "backward":
        return attach_highres_backward(out, highres.rename(columns={"station": "site_id"}), "site_id")
    out["date"] = out["date"].dt.date
    out = out.merge(highres.rename(columns={"station": "site_id"}), on=["site_id", "date"], how="left")
    return out.drop(columns=["date"])


def attach_highres_to_test(test: pd.DataFrame, station: str, highres: pd.DataFrame) -> pd.DataFrame:
    out = test.copy()
    ts = pd.to_datetime(out["timestamp"], errors="coerce")
    out["date"] = ts.dt.normalize()
    h = highres.loc[highres["station"].eq(station)].copy()
    if HIGHRES_MATCH_MODE == "backward":
        out["site_id"] = station
        return attach_highres_backward(out, h.rename(columns={"station": "site_id"}), "site_id")
    out["date"] = out["date"].dt.date
    out = out.merge(h.drop(columns=["station"]), on="date", how="left")
    return out.drop(columns=["date"])


def attach_highres_backward(base: pd.DataFrame, highres: pd.DataFrame, station_col: str) -> pd.DataFrame:
    parts = []
    for station, group in base.groupby(station_col, sort=False):
        left = group.copy()
        left["_row_order"] = np.arange(len(left))
        left["date"] = pd.to_datetime(left["date"], errors="coerce").dt.normalize()
        right = highres.loc[highres[station_col].eq(station)].copy()
        right["hr_source_date"] = pd.to_datetime(right["date"], errors="coerce").dt.normalize()
        right = right.drop(columns=["date", station_col]).sort_values("hr_source_date")
        joined = pd.merge_asof(
            left.sort_values("date"), right, left_on="date", right_on="hr_source_date",
            direction="backward", tolerance=pd.Timedelta(days=HIGHRES_MAX_AGE_DAYS),
        )
        joined["hr_observation_age_days"] = (
            joined["date"] - joined["hr_source_date"]
        ).dt.total_seconds() / 86400.0
        joined["hr_observation_available"] = joined["hr_source_date"].notna().astype(float)
        parts.append(joined.sort_values("_row_order").drop(columns=["_row_order", "date", "hr_source_date"]))
    return pd.concat(parts, ignore_index=True)


def fill_highres(train: pd.DataFrame, tests: dict[str, pd.DataFrame], hr_cols: list[str]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]:
    audit_rows = []
    med = train[hr_cols].median(numeric_only=True)
    for c in hr_cols:
        audit_rows.append({"dataset": "train_before_fill", "feature": c, "missing_fraction": float(train[c].isna().mean())})
        train[c] = train[c].fillna(med[c])
        audit_rows.append({"dataset": "train_after_fill", "feature": c, "missing_fraction": float(train[c].isna().mean())})
    out_tests = {}
    for station, test in tests.items():
        t = test.copy()
        for c in hr_cols:
            audit_rows.append({"dataset": f"{station}_before_fill", "feature": c, "missing_fraction": float(t[c].isna().mean())})
            t[c] = t[c].fillna(med[c])
            audit_rows.append({"dataset": f"{station}_after_fill", "feature": c, "missing_fraction": float(t[c].isna().mean())})
        out_tests[station] = t
    return train, out_tests, pd.DataFrame(audit_rows)


def prepare_data_with_highres():
    train_file, external_file = require_highres_files()
    train_base, tests_base, base_features = soilwind.prepare_data()
    train_hr, train_hr_cols = clean_highres(pd.read_csv(train_file))
    ext_hr, ext_hr_cols = clean_highres(pd.read_csv(external_file))
    hr_cols = sorted(set(train_hr_cols).intersection(ext_hr_cols))
    if not hr_cols:
        raise RuntimeError("No shared high-resolution feature columns between CRO-6 training and ICOS external files.")

    train = attach_highres_to_train(train_base, train_hr[["station", "date"] + hr_cols], base_features)
    tests = {station: attach_highres_to_test(test, station, ext_hr[["station", "date"] + hr_cols]) for station, test in tests_base.items()}
    if HIGHRES_MATCH_MODE == "backward":
        hr_cols = hr_cols + ["hr_observation_age_days", "hr_observation_available"]
    train, tests, audit = fill_highres(train, tests, hr_cols)
    features = base_features + hr_cols
    return train, tests, features, audit, hr_cols


def run_one(station: str, strategy: str, sites, train_all: pd.DataFrame, test: pd.DataFrame, features: list[str]):
    train = train_all if sites is None else train_all.loc[train_all["site_id"].isin(sites)].copy()
    state_cols = ["SW_IN_F", "available_energy", "USTAR", "TA_F_MDS", "T_rad_minus_TA", "H_PMOST_iterative", "HEIGHTC_m"]
    weights = sim.sim_weights(train, test, state_cols, gamma=1.50, min_w=0.35, max_w=3.0)
    pred_res = sim.fit_pred(train, test, features, "residual_iterative", True, weights, seed=20260781)
    pred_dir = sim.fit_pred(train, test, features, "H_F_MDS", False, weights, seed=20260791)
    pred_fusion = 0.35 * pred_res + 0.65 * pred_dir
    rows = [
        {"station": station, "strategy": strategy, "model": "PMOST baseline", "source_sites": ",".join(sorted(train["site_id"].unique())), **soilwind.src.aug.metrics(test["H_F_MDS"], test["H_PMOST_iterative"])},
        {"station": station, "strategy": strategy, "model": "Residual path", "source_sites": ",".join(sorted(train["site_id"].unique())), **soilwind.src.aug.metrics(test["H_F_MDS"], pred_res)},
        {"station": station, "strategy": strategy, "model": "Direct path", "source_sites": ",".join(sorted(train["site_id"].unique())), **soilwind.src.aug.metrics(test["H_F_MDS"], pred_dir)},
        {"station": station, "strategy": strategy, "model": "Fusion output", "source_sites": ",".join(sorted(train["site_id"].unique())), **soilwind.src.aug.metrics(test["H_F_MDS"], pred_fusion)},
    ]
    pred = test[["timestamp", "H_F_MDS", "H_PMOST_iterative"]].copy()
    pred["station"] = station
    pred["strategy"] = strategy
    pred["source_sites"] = ",".join(sorted(train["site_id"].unique()))
    pred["H_residual_path"] = pred_res
    pred["H_direct_path"] = pred_dir
    pred["H_PMOST_RADS"] = pred_fusion
    return pd.DataFrame(rows), pred


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, tests, features, audit, hr_cols = prepare_data_with_highres()
    audit.to_csv(OUT_DIR / "highres_feature_fill_audit.csv", index=False)
    (OUT_DIR / "highres_feature_columns.txt").write_text("\n".join(hr_cols), encoding="utf-8")

    all_rows = []
    all_preds = []
    for station, test in tests.items():
        for strategy, sites in STRATEGIES.items():
            print("RUN", station, strategy, "n_features", len(features), flush=True)
            rows, pred = run_one(station, strategy, sites, train, test, features)
            all_rows.append(rows)
            all_preds.append(pred)
            print(rows.to_string(index=False), flush=True)

    metrics = pd.concat(all_rows, ignore_index=True)
    preds = pd.concat(all_preds, ignore_index=True)
    metrics.to_csv(OUT_DIR / "external_highres_state_augmented_metrics.csv", index=False)
    preds.to_csv(OUT_DIR / "external_highres_state_augmented_predictions.csv", index=False)
    top = metrics.sort_values(["station", "R2"], ascending=[True, False]).groupby("station").head(12)
    top.to_csv(OUT_DIR / "external_highres_state_augmented_top_by_station.csv", index=False)
    print("ALL DONE")
    print(top.to_string(index=False))
    print("out_dir", OUT_DIR)


if __name__ == "__main__":
    main()
