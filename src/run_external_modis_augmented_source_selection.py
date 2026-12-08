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
OUT_DIR = output_root() / "112_external_modis_augmented_source_selection"
AUG_SCRIPT = AGENT_DIR / "run_external_modis_augmented_simstrong.py"
SIM_FILE = AGENT_DIR / "run_cro6_similarity_weighted_multi_regime_strong.py"
CRO_DIR = DATA_DIR / "23_cro6_zero_ec_dataset"
CONFIG_FILE = Path(__file__).resolve().parents[1] / "config" / "cro6_base_features.json"
CRO6_MODIS = DATA_DIR / "89_cro6_modis_thermal_vegetation_state" / "simstrong_with_modis_thermal_vegetation_features.csv"
TRAIN_FILE = CRO_DIR / "pmost_predictions_cro6_v2_features.csv"


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


aug = import_module(AUG_SCRIPT, "aug")
sim = import_module(SIM_FILE, "simstrong")

STRATEGIES = {
    "all_cro6": None,
    "europe_only": ["DE-Geb", "DE-Kli"],
    "us_only": ["US-CRT", "US-Ne1", "US-Ne2", "US-Ne3"],
    "no_mead": ["DE-Geb", "DE-Kli", "US-CRT"],
}


def prepare_data():
    cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    base_features = cfg["features"]
    cro_modis_sample = pd.read_csv(CRO6_MODIS, nrows=200)
    modis_cols = aug.modis_feature_cols(cro_modis_sample)
    ext_modis = aug.post.build_external_modis()
    train_raw = aug.prepare_train(base_features, modis_cols)
    features = base_features + modis_cols
    tests = {}
    for station in ["FR-Aur", "FR-EM2", "DE-RuS"]:
        test_raw = aug.attach_modis_to_external(aug.build_test_base(station, base_features), station, ext_modis)
        _, test = aug.fill_features(train_raw, test_raw, features)
        tests[station] = test
    train, _ = aug.fill_features(train_raw, tests["FR-Aur"].iloc[:0].copy(), features)
    return train, tests, features


def run_one(station: str, strategy: str, sites, train_all: pd.DataFrame, test: pd.DataFrame, features: list[str]):
    train = train_all if sites is None else train_all.loc[train_all["site_id"].isin(sites)].copy()
    state_cols = ["SW_IN_F", "available_energy", "USTAR", "TA_F_MDS", "T_rad_minus_TA", "H_PMOST_iterative", "HEIGHTC_m"]
    weights = sim.sim_weights(train, test, state_cols, gamma=1.50, min_w=0.35, max_w=3.0)
    pred_res = sim.fit_pred(train, test, features, "residual_iterative", True, weights, seed=20260741)
    pred_dir = sim.fit_pred(train, test, features, "H_F_MDS", False, weights, seed=20260751)
    pred_fusion = 0.35 * pred_res + 0.65 * pred_dir
    rows = [
        {"station": station, "strategy": strategy, "model": "PMOST baseline", "source_sites": ",".join(sorted(train["site_id"].unique())), **aug.metrics(test["H_F_MDS"], test["H_PMOST_iterative"])},
        {"station": station, "strategy": strategy, "model": "Residual path", "source_sites": ",".join(sorted(train["site_id"].unique())), **aug.metrics(test["H_F_MDS"], pred_res)},
        {"station": station, "strategy": strategy, "model": "Direct path", "source_sites": ",".join(sorted(train["site_id"].unique())), **aug.metrics(test["H_F_MDS"], pred_dir)},
        {"station": station, "strategy": strategy, "model": "Fusion output", "source_sites": ",".join(sorted(train["site_id"].unique())), **aug.metrics(test["H_F_MDS"], pred_fusion)},
    ]
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, tests, features = prepare_data()
    all_rows = []
    for station, test in tests.items():
        for strategy, sites in STRATEGIES.items():
            print("RUN", station, strategy, flush=True)
            rows = run_one(station, strategy, sites, train, test, features)
            all_rows.append(rows)
            print(rows.to_string(index=False), flush=True)
    metrics = pd.concat(all_rows, ignore_index=True)
    metrics.to_csv(OUT_DIR / "external_modis_augmented_source_selection_metrics.csv", index=False)
    top = metrics.sort_values(["station", "R2"], ascending=[True, False]).groupby("station").head(12)
    top.to_csv(OUT_DIR / "external_modis_augmented_source_selection_top_by_station.csv", index=False)
    print("ALL DONE")
    print(top.to_string(index=False))
    print("out_dir", OUT_DIR)


if __name__ == "__main__":
    main()
