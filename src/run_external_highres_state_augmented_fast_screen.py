from __future__ import annotations
from package_paths import data_root, output_root

import importlib.util
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


def find_data_dir() -> Path:
    return data_root()

DATA_DIR = data_root()
AGENT_DIR = Path(__file__).resolve().parent
OUT_DIR = output_root() / "124_external_highres_state_augmented_fast_screen"
FULL_SCRIPT = AGENT_DIR / "run_external_highres_state_augmented_source_selection.py"
SOILWIND_SCRIPT = AGENT_DIR / "run_external_modis_soilwind_augmented_source_selection.py"


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


full = import_module(FULL_SCRIPT, "highres_full")
soilwind = import_module(SOILWIND_SCRIPT, "soilwind_fast")

STRATEGIES = {
    "all_cro6": None,
    "europe_only": ["DE-Geb", "DE-Kli"],
    "no_mead": ["DE-Geb", "DE-Kli", "US-CRT"],
}


def metrics(y, pred) -> dict:
    return soilwind.src.aug.metrics(y, pred)


def model_params(seed: int) -> dict:
    return dict(
        objective="regression",
        n_estimators=260,
        learning_rate=0.045,
        num_leaves=24,
        min_child_samples=120,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=10.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def fit_one(train: pd.DataFrame, test: pd.DataFrame, features: list[str], target: str, add_base: bool, seed: int) -> np.ndarray:
    model = lgb.LGBMRegressor(**model_params(seed))
    model.fit(train[features], train[target])
    pred = model.predict(test[features])
    if add_base:
        pred = test["H_PMOST_iterative"].to_numpy(float) + pred
    return pred


def run_one(station: str, strategy: str, sites, train_all: pd.DataFrame, test: pd.DataFrame, features: list[str]):
    train = train_all if sites is None else train_all.loc[train_all["site_id"].isin(sites)].copy()
    pred_res = fit_one(train, test, features, "residual_iterative", True, seed=20260801)
    pred_dir = fit_one(train, test, features, "H_F_MDS", False, seed=20260811)
    pred_fusion = 0.35 * pred_res + 0.65 * pred_dir
    rows = [
        {"station": station, "strategy": strategy, "model": "PMOST baseline", "source_sites": ",".join(sorted(train["site_id"].unique())), **metrics(test["H_F_MDS"], test["H_PMOST_iterative"])},
        {"station": station, "strategy": strategy, "model": "Residual path fast", "source_sites": ",".join(sorted(train["site_id"].unique())), **metrics(test["H_F_MDS"], pred_res)},
        {"station": station, "strategy": strategy, "model": "Direct path fast", "source_sites": ",".join(sorted(train["site_id"].unique())), **metrics(test["H_F_MDS"], pred_dir)},
        {"station": station, "strategy": strategy, "model": "Fusion output fast", "source_sites": ",".join(sorted(train["site_id"].unique())), **metrics(test["H_F_MDS"], pred_fusion)},
    ]
    pred = test[["timestamp", "H_F_MDS", "H_PMOST_iterative"]].copy()
    pred["station"] = station
    pred["strategy"] = strategy
    pred["H_residual_path_fast"] = pred_res
    pred["H_direct_path_fast"] = pred_dir
    pred["H_PMOST_RADS_fast"] = pred_fusion
    return pd.DataFrame(rows), pred


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, tests, features, audit, hr_cols = full.prepare_data_with_highres()
    audit.to_csv(OUT_DIR / "highres_feature_fill_audit.csv", index=False)
    (OUT_DIR / "highres_feature_columns.txt").write_text("\n".join(hr_cols), encoding="utf-8")
    all_rows = []
    all_preds = []
    for station, test in tests.items():
        for strategy, sites in STRATEGIES.items():
            print("RUN", station, strategy, "n_train", len(train if sites is None else train.loc[train["site_id"].isin(sites)]), "n_test", len(test), flush=True)
            rows, pred = run_one(station, strategy, sites, train, test, features)
            all_rows.append(rows)
            all_preds.append(pred)
            print(rows.to_string(index=False), flush=True)
    metrics_df = pd.concat(all_rows, ignore_index=True)
    preds = pd.concat(all_preds, ignore_index=True)
    metrics_df.to_csv(OUT_DIR / "external_highres_state_fast_screen_metrics.csv", index=False)
    preds.to_csv(OUT_DIR / "external_highres_state_fast_screen_predictions.csv", index=False)
    top = metrics_df.sort_values(["station", "R2"], ascending=[True, False]).groupby("station").head(8)
    top.to_csv(OUT_DIR / "external_highres_state_fast_screen_top_by_station.csv", index=False)
    print("ALL DONE")
    print(top.to_string(index=False))
    print("out_dir", OUT_DIR)


if __name__ == "__main__":
    main()
