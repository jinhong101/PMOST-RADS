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
CRO_DIR = DATA_DIR / "23_cro6_zero_ec_dataset"
OUT_DIR = output_root() / "110_external_modis_augmented_simstrong"
TRAIN_FILE = CRO_DIR / "pmost_predictions_cro6_v2_features.csv"
CONFIG_FILE = Path(__file__).resolve().parents[1] / "config" / "cro6_base_features.json"
CRO6_MODIS = DATA_DIR / "89_cro6_modis_thermal_vegetation_state" / "simstrong_with_modis_thermal_vegetation_features.csv"
MODIS_POST_SCRIPT = AGENT_DIR / "run_external_modis_postprocess.py"
FOUR_SCRIPT = AGENT_DIR / "run_icos_four_site_external_validation_simstrong.py"
DE_RUS_SCRIPT = AGENT_DIR / "run_icos_de_rus_external_validation_simstrong.py"
FR_EM2_SCRIPT = AGENT_DIR / "run_fr_em2_archive_height_experiments.py"
SIM_FILE = AGENT_DIR / "run_cro6_similarity_weighted_multi_regime_strong.py"


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


post = import_module(MODIS_POST_SCRIPT, "modis_post")
four = import_module(FOUR_SCRIPT, "four")
de_rus = import_module(DE_RUS_SCRIPT, "de_rus")
fr_em2 = import_module(FR_EM2_SCRIPT, "fr_em2")
sim = import_module(SIM_FILE, "simstrong")
base = de_rus


def metrics(y, pred) -> dict:
    return base.metrics(y, pred)


def build_test_base(station: str, features: list[str]) -> pd.DataFrame:
    if station == "FR-Aur":
        test, _ = four.build_station("FR-Aur", features)
        return test
    if station == "DE-RuS":
        test, _ = de_rus.build_de_rus(features)
        return test
    if station == "FR-EM2":
        raw = fr_em2.read_fr_em2_raw()
        hc_table = fr_em2.read_heightc_table()
        z_table = fr_em2.read_observation_height_table()
        hc = fr_em2.attach_asof(raw["timestamp"], hc_table, "HEIGHTC", float(hc_table["HEIGHTC"].median())).to_numpy(float)
        z = fr_em2.attach_asof(raw["timestamp"], z_table, "height", float(z_table["height"].median())).to_numpy(float)
        built = fr_em2.build_pmost_vector(raw, hc, z)
        built = de_rus.add_features(built).replace([np.inf, -np.inf], np.nan)
        built["site_id"] = "FR-EM2"
        return built
    raise ValueError(station)


def modis_feature_cols(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if (c.startswith("mod11_") or c.startswith("mod13_") or c.startswith("modis_"))
        and pd.api.types.is_numeric_dtype(df[c])
    ]


def attach_modis_to_external(test: pd.DataFrame, station: str, ext_modis: pd.DataFrame) -> pd.DataFrame:
    out = test.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce") if "timestamp" in out.columns else pd.to_datetime(out["TIMESTAMP_START"].astype(str), format="%Y%m%d%H%M", errors="coerce")
    out["date"] = out["timestamp"].dt.normalize()
    out["site_id"] = station
    modis_cols = [
        c
        for c in ext_modis.columns
        if c in ["site_id", "date"] or c.startswith("mod11_") or c.startswith("mod13_") or c.startswith("modis_")
    ]
    mod = ext_modis[modis_cols].drop_duplicates(subset=["site_id", "date"])
    return out.merge(mod, on=["site_id", "date"], how="left")


def prepare_train(base_features: list[str], modis_cols: list[str]) -> pd.DataFrame:
    train = pd.read_csv(TRAIN_FILE)
    modis = pd.read_csv(CRO6_MODIS)
    keep_modis = ["site_id", "TIMESTAMP_START"] + modis_cols
    train = train.merge(modis[keep_modis], on=["site_id", "TIMESTAMP_START"], how="left")
    return train.replace([np.inf, -np.inf], np.nan)


def fill_features(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train.copy()
    test = test.copy()
    med = train[features].median(numeric_only=True)
    for f in features:
        if f not in train.columns:
            train[f] = 0.0
        if f not in test.columns:
            test[f] = med.get(f, 0.0)
        train[f] = train[f].fillna(train.groupby("site_id")[f].transform("median")).fillna(med.get(f, 0.0))
        test[f] = test[f].fillna(test.groupby("site_id")[f].transform("median")).fillna(med.get(f, 0.0))
    need_train = ["site_id", "H_F_MDS", "H_PMOST_iterative", "residual_iterative"] + features
    train = train.dropna(subset=[c for c in need_train if c in train.columns]).copy()
    test = test.dropna(subset=["H_F_MDS", "H_PMOST_iterative"] + features).copy()
    return train, test


def run_station(station: str, train: pd.DataFrame, test: pd.DataFrame, features: list[str], label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    state_cols = ["SW_IN_F", "available_energy", "USTAR", "TA_F_MDS", "T_rad_minus_TA", "H_PMOST_iterative", "HEIGHTC_m"]
    weights = sim.sim_weights(train, test, state_cols, gamma=1.50, min_w=0.35, max_w=3.0)
    pred_res = sim.fit_pred(train, test, features, "residual_iterative", True, weights, seed=20260741)
    pred_dir = sim.fit_pred(train, test, features, "H_F_MDS", False, weights, seed=20260751)
    pred_fusion = 0.35 * pred_res + 0.65 * pred_dir
    rows = [
        {"station": station, "feature_set": label, "model": "PMOST baseline", **metrics(test["H_F_MDS"], test["H_PMOST_iterative"])},
        {"station": station, "feature_set": label, "model": "Residual path", **metrics(test["H_F_MDS"], pred_res)},
        {"station": station, "feature_set": label, "model": "Direct path", **metrics(test["H_F_MDS"], pred_dir)},
        {"station": station, "feature_set": label, "model": "Fusion output", **metrics(test["H_F_MDS"], pred_fusion)},
    ]
    if "H_F_MDS_QC" in test.columns:
        qc = test.loc[test["H_F_MDS_QC"] == 0].copy()
        if len(qc) > 1000:
            rows.append({"station": station, "feature_set": label, "model": "Fusion output QC0", **metrics(qc["H_F_MDS"], pred_fusion[qc.index])})
    pred = test[["timestamp", "H_F_MDS", "H_PMOST_iterative"]].copy()
    pred["H_residual_path"] = pred_res
    pred["H_direct_path"] = pred_dir
    pred["H_PMOST_RADS"] = pred_fusion
    pred["station"] = station
    pred["feature_set"] = label
    return pd.DataFrame(rows), pred


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    base_features = cfg["features"]
    cro_modis = pd.read_csv(CRO6_MODIS, nrows=200)
    modis_cols = modis_feature_cols(cro_modis)
    ext_modis = post.build_external_modis()
    train_raw = prepare_train(base_features, modis_cols)
    all_rows = []
    all_preds = []
    for station in ["FR-Aur", "FR-EM2", "DE-RuS"]:
        print("BUILD", station, flush=True)
        test_raw = attach_modis_to_external(build_test_base(station, base_features), station, ext_modis)
        for label, feats in {
            "base_features": base_features,
            "base_plus_modis": base_features + modis_cols,
        }.items():
            print("RUN", station, label, flush=True)
            train, test = fill_features(train_raw, test_raw, feats)
            rows, pred = run_station(station, train, test, feats, label)
            all_rows.append(rows)
            all_preds.append(pred)
            print(rows.to_string(index=False), flush=True)
    metrics_df = pd.concat(all_rows, ignore_index=True)
    metrics_df.to_csv(OUT_DIR / "external_modis_augmented_simstrong_metrics.csv", index=False)
    pd.concat(all_preds, ignore_index=True).to_csv(OUT_DIR / "external_modis_augmented_simstrong_predictions.csv", index=False)
    top = metrics_df.sort_values(["station", "R2"], ascending=[True, False]).groupby("station").head(12)
    top.to_csv(OUT_DIR / "external_modis_augmented_simstrong_top_by_station.csv", index=False)
    print("ALL DONE")
    print(top.to_string(index=False))
    print("out_dir", OUT_DIR)


if __name__ == "__main__":
    main()
