from __future__ import annotations
from package_paths import data_root, output_root

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


def find_data_dir() -> Path:
    return data_root()

DATA_DIR = data_root()
AGENT_DIR = Path(__file__).resolve().parent
OUT_DIR = output_root() / "114_external_modis_soilwind_source_selection"
SOURCE_SCRIPT = AGENT_DIR / "run_external_modis_augmented_source_selection.py"
SIM_FILE = AGENT_DIR / "run_cro6_similarity_weighted_multi_regime_strong.py"
CRO_DIR = DATA_DIR / "23_cro6_zero_ec_dataset"
CONFIG_FILE = Path(__file__).resolve().parents[1] / "config" / "cro6_base_features.json"
CRO6_MODIS = DATA_DIR / "89_cro6_modis_thermal_vegetation_state" / "simstrong_with_modis_thermal_vegetation_features.csv"


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


src = import_module(SOURCE_SCRIPT, "source_selection")
sim = import_module(SIM_FILE, "simstrong")

STRATEGIES = {
    "all_cro6": None,
    "europe_only": ["DE-Geb", "DE-Kli"],
    "us_only": ["US-CRT", "US-Ne1", "US-Ne2", "US-Ne3"],
    "no_mead": ["DE-Geb", "DE-Kli", "US-CRT"],
}

EXTERNAL_STATE_FILES = {
    "FR-Aur": DATA_DIR
    / "ICOS"
    / "FR-Aur"
    / "ICOS_FR-Aur_FLUXNET_2005-2024_v1.3_r1"
    / "ICOS_FR-Aur_FLUXNET_FLUXMET_HH_2005-2024_v1.3_r1.csv",
    "FR-EM2": DATA_DIR
    / "ICOS"
    / "FR-EM2"
    / "ICOSETC_FR-EM2_ARCHIVE_L2"
    / "ICOSETC_FR-EM2_FLUXNET_HH_L2.csv",
    "DE-RuS": DATA_DIR
    / "ICOS"
    / "DE-RuS"
    / "ICOSETC_DE-RuS_ARCHIVE_L2"
    / "ICOSETC_DE-RuS_FLUXNET_HH_L2.csv",
}


def timestamp_key_from_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(12).str[:12]


def state_features_from_raw(path: Path, site_id: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    header = pd.read_csv(path, nrows=0).columns.tolist()
    state_cols = [
        c
        for c in header
        if c == "TIMESTAMP_START"
        or c == "WD"
        or (c.startswith("SWC_F_MDS_") and not c.endswith("_QC"))
        or (c.startswith("TS_F_MDS_") and not c.endswith("_QC"))
    ]
    df = pd.read_csv(path, usecols=state_cols)
    df["timestamp_key"] = timestamp_key_from_series(df["TIMESTAMP_START"])
    df["site_id"] = site_id

    numeric_cols = [c for c in state_cols if c != "TIMESTAMP_START"]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace(-9999, np.nan)

    if "WD" in df.columns:
        wd = np.deg2rad(df["WD"].where(df["WD"].between(0, 360)))
        df["met_wd_sin"] = np.sin(wd)
        df["met_wd_cos"] = np.cos(wd)
    else:
        df["met_wd_sin"] = np.nan
        df["met_wd_cos"] = np.nan

    swc_cols = [c for c in df.columns if c.startswith("SWC_F_MDS_")]
    ts_cols = [c for c in df.columns if c.startswith("TS_F_MDS_")]
    if swc_cols:
        swc = df[swc_cols]
        df["met_swc_mean"] = swc.mean(axis=1, skipna=True)
        df["met_swc_min"] = swc.min(axis=1, skipna=True)
        df["met_swc_max"] = swc.max(axis=1, skipna=True)
        df["met_swc_range"] = df["met_swc_max"] - df["met_swc_min"]
        df["met_swc_valid_n"] = swc.notna().sum(axis=1)
    else:
        for c in ["met_swc_mean", "met_swc_min", "met_swc_max", "met_swc_range", "met_swc_valid_n"]:
            df[c] = np.nan

    if ts_cols:
        ts = df[ts_cols]
        df["met_ts_mean"] = ts.mean(axis=1, skipna=True)
        df["met_ts_min"] = ts.min(axis=1, skipna=True)
        df["met_ts_max"] = ts.max(axis=1, skipna=True)
        df["met_ts_range"] = df["met_ts_max"] - df["met_ts_min"]
        df["met_ts_valid_n"] = ts.notna().sum(axis=1)
    else:
        for c in ["met_ts_mean", "met_ts_min", "met_ts_max", "met_ts_range", "met_ts_valid_n"]:
            df[c] = np.nan

    keep = [
        "site_id",
        "timestamp_key",
        "met_wd_sin",
        "met_wd_cos",
        "met_swc_mean",
        "met_swc_min",
        "met_swc_max",
        "met_swc_range",
        "met_swc_valid_n",
        "met_ts_mean",
        "met_ts_min",
        "met_ts_max",
        "met_ts_range",
        "met_ts_valid_n",
    ]
    return df[keep].drop_duplicates(["site_id", "timestamp_key"])


def cro_raw_file(site_id: str) -> Path:
    site_dir = DATA_DIR / "02_raw_downloads" / "CRO" / site_id
    files = sorted(site_dir.glob("*FULLSET_HH*.csv"))
    if not files:
        files = sorted(site_dir.glob("*FULLSET_HR*.csv"))
    if not files:
        raise FileNotFoundError(f"No FULLSET HH/HR file for {site_id}")
    return files[0]


def build_train_state(site_ids: list[str]) -> pd.DataFrame:
    parts = []
    for site in site_ids:
        path = cro_raw_file(site)
        print("TRAIN_STATE", site, path.name, flush=True)
        parts.append(state_features_from_raw(path, site))
    return pd.concat(parts, ignore_index=True)


def attach_state_to_train(train: pd.DataFrame, state: pd.DataFrame) -> pd.DataFrame:
    out = train.copy()
    out["timestamp_key"] = timestamp_key_from_series(out["TIMESTAMP_START"])
    return out.merge(state, on=["site_id", "timestamp_key"], how="left")


def attach_state_to_test(test: pd.DataFrame, station: str) -> pd.DataFrame:
    out = test.copy()
    if "timestamp" in out.columns:
        ts = pd.to_datetime(out["timestamp"], errors="coerce")
    else:
        ts = pd.to_datetime(out["TIMESTAMP_START"].astype(str), format="%Y%m%d%H%M", errors="coerce")
    out["timestamp_key"] = ts.dt.strftime("%Y%m%d%H%M")
    state = state_features_from_raw(EXTERNAL_STATE_FILES[station], station)
    return out.merge(state, on=["site_id", "timestamp_key"], how="left")


def prepare_data():
    cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    base_features = cfg["features"]
    cro_modis_sample = pd.read_csv(CRO6_MODIS, nrows=200)
    modis_cols = src.aug.modis_feature_cols(cro_modis_sample)
    ext_modis = src.aug.post.build_external_modis()
    train_raw = src.aug.prepare_train(base_features, modis_cols)
    source_sites = sorted(train_raw["site_id"].unique())
    state_train = build_train_state(source_sites)
    train_raw = attach_state_to_train(train_raw, state_train)

    state_cols = [
        "met_wd_sin",
        "met_wd_cos",
        "met_swc_mean",
        "met_swc_min",
        "met_swc_max",
        "met_swc_range",
        "met_swc_valid_n",
        "met_ts_mean",
        "met_ts_min",
        "met_ts_max",
        "met_ts_range",
        "met_ts_valid_n",
    ]
    features = base_features + modis_cols + state_cols
    tests = {}
    for station in ["FR-Aur", "FR-EM2", "DE-RuS"]:
        test_raw = src.aug.attach_modis_to_external(src.aug.build_test_base(station, base_features), station, ext_modis)
        test_raw = attach_state_to_test(test_raw, station)
        _, test = src.aug.fill_features(train_raw, test_raw, features)
        tests[station] = test
    train, _ = src.aug.fill_features(train_raw, tests["FR-Aur"].iloc[:0].copy(), features)
    return train, tests, features


def run_one(station: str, strategy: str, sites, train_all: pd.DataFrame, test: pd.DataFrame, features: list[str]):
    train = train_all if sites is None else train_all.loc[train_all["site_id"].isin(sites)].copy()
    state_cols = ["SW_IN_F", "available_energy", "USTAR", "TA_F_MDS", "T_rad_minus_TA", "H_PMOST_iterative", "HEIGHTC_m"]
    weights = sim.sim_weights(train, test, state_cols, gamma=1.50, min_w=0.35, max_w=3.0)
    pred_res = sim.fit_pred(train, test, features, "residual_iterative", True, weights, seed=20260741)
    pred_dir = sim.fit_pred(train, test, features, "H_F_MDS", False, weights, seed=20260751)
    pred_fusion = 0.35 * pred_res + 0.65 * pred_dir
    rows = [
        {"station": station, "strategy": strategy, "model": "PMOST baseline", "source_sites": ",".join(sorted(train["site_id"].unique())), **src.aug.metrics(test["H_F_MDS"], test["H_PMOST_iterative"])},
        {"station": station, "strategy": strategy, "model": "Residual path", "source_sites": ",".join(sorted(train["site_id"].unique())), **src.aug.metrics(test["H_F_MDS"], pred_res)},
        {"station": station, "strategy": strategy, "model": "Direct path", "source_sites": ",".join(sorted(train["site_id"].unique())), **src.aug.metrics(test["H_F_MDS"], pred_dir)},
        {"station": station, "strategy": strategy, "model": "Fusion output", "source_sites": ",".join(sorted(train["site_id"].unique())), **src.aug.metrics(test["H_F_MDS"], pred_fusion)},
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
    train, tests, features = prepare_data()
    all_rows = []
    all_preds = []
    feature_audit = pd.DataFrame(
        [
            {"dataset": "train", "feature": f, "missing_fraction": float(train[f].isna().mean())}
            for f in features
            if f.startswith("met_")
        ]
    )
    feature_audit.to_csv(OUT_DIR / "soilwind_feature_audit.csv", index=False)
    for station, test in tests.items():
        for strategy, sites in STRATEGIES.items():
            print("RUN", station, strategy, flush=True)
            rows, pred = run_one(station, strategy, sites, train, test, features)
            all_rows.append(rows)
            all_preds.append(pred)
            print(rows.to_string(index=False), flush=True)
    metrics = pd.concat(all_rows, ignore_index=True)
    preds = pd.concat(all_preds, ignore_index=True)
    metrics.to_csv(OUT_DIR / "external_modis_soilwind_source_selection_metrics.csv", index=False)
    preds.to_csv(OUT_DIR / "external_modis_soilwind_source_selection_predictions.csv", index=False)
    top = metrics.sort_values(["station", "R2"], ascending=[True, False]).groupby("station").head(12)
    top.to_csv(OUT_DIR / "external_modis_soilwind_source_selection_top_by_station.csv", index=False)
    print("ALL DONE")
    print(top.to_string(index=False))
    print("out_dir", OUT_DIR)


if __name__ == "__main__":
    main()
