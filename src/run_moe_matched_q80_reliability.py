"""Matched half-hour H validation for the domain-weighted MOE and q80 reliability."""

from __future__ import annotations
from package_paths import data_root, output_root

import importlib.util
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


DATA_DIR = data_root()
AGENT_DIR = Path(__file__).resolve().parent
OUT_DIR = output_root() / "136_moe_matched_q80_reliability"
MOE_PRED_FILE = DATA_DIR / "129_external_domain_weighted_moe" / "external_domain_weighted_moe_predictions.csv"
SITES = ["DE-Geb", "DE-Kli", "US-CRT", "US-Ne1", "US-Ne2", "US-Ne3"]
EXTERNAL_SITES = ["DE-RuS", "FR-Aur", "FR-EM2"]


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


moe = import_module(AGENT_DIR / "run_external_domain_weighted_moe.py", "moe_base")


RISK_FEATURES = [
    "doy_sin", "doy_cos", "SW_IN_F", "available_energy",
    "HEIGHTC_m", "T_rad_minus_TA", "abs_T_rad_minus_TA", "USTAR",
    "H_PMOST_iterative", "pmost_available_energy_ratio",
    "energy_height", "energy_abs_tgrad",
]


def metric(obs, pred) -> dict:
    x = pd.to_numeric(obs, errors="coerce").to_numpy(float)
    y = pd.to_numeric(pred, errors="coerce").to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    err = y - x
    return {
        "n": int(len(x)),
        "R2": float(1 - np.sum(err**2) / np.sum((x - x.mean()) ** 2)),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAE": float(np.mean(np.abs(err))),
        "Bias": float(np.mean(err)),
    }


def add_risk_features(frame: pd.DataFrame, timestamp_col: str) -> pd.DataFrame:
    out = frame.copy()
    ts = pd.to_datetime(out[timestamp_col], errors="coerce")
    doy = ts.dt.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * doy / 366.0)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 366.0)
    if "VPD_best" not in out:
        for candidate in ["VPD_F_MDS", "VPD_F", "VPD"]:
            if candidate in out:
                out["VPD_best"] = pd.to_numeric(out[candidate], errors="coerce")
                break
        else:
            out["VPD_best"] = np.nan
    out["abs_T_rad_minus_TA"] = pd.to_numeric(out["T_rad_minus_TA"], errors="coerce").abs()
    energy = pd.to_numeric(out["available_energy"], errors="coerce")
    pmost = pd.to_numeric(out["H_PMOST_iterative"], errors="coerce")
    vpd = pd.to_numeric(out["VPD_best"], errors="coerce")
    sw = pd.to_numeric(out["SW_IN_F"], errors="coerce")
    height = pd.to_numeric(out["HEIGHTC_m"], errors="coerce")
    out["pmost_available_energy_ratio"] = pmost / (energy.abs() + 1e-6)
    out["energy_vpd"] = energy * vpd
    out["sw_vpd"] = sw * vpd
    out["energy_height"] = energy * height
    out["energy_abs_tgrad"] = energy * out["abs_T_rad_minus_TA"]
    out[RISK_FEATURES] = out[RISK_FEATURES].replace([np.inf, -np.inf], np.nan)
    return out


def timestamp_from_train(frame: pd.DataFrame) -> pd.Series:
    text = frame["TIMESTAMP_START"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(12)
    return pd.to_datetime(text.str[:12], format="%Y%m%d%H%M", errors="coerce")


def fit_loso_moe(train: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, list[dict]]:
    parts, audits = [], []
    for fold, held in enumerate(SITES):
        tr = train[train["site_id"].ne(held)].copy()
        te = train[train["site_id"].eq(held)].copy()
        state_cols = moe.usable_cols(tr, te, moe.STATE_COLS, max_missing=0.50)
        domain_candidates = [c for c in features if c.startswith(("hr_", "met_"))] + state_cols
        domain_cols = moe.usable_cols(tr, te, list(dict.fromkeys(domain_candidates)), max_missing=0.95)
        w_state = moe.state_similarity_weights(tr, te, state_cols, gamma=1.6)
        w_domain = moe.domain_classifier_weights(tr, te, domain_cols)
        weights = np.clip(w_state * w_domain, 0.15, 6.0)
        weights = weights / np.mean(weights)
        pred_res = moe.fit_pred_weighted(
            tr, te, features, "residual_iterative", True, weights, 20261101 + fold
        )
        pred_dir = moe.fit_pred_weighted(
            tr, te, features, "H_F_MDS", False, weights, 20261201 + fold
        )
        out = te.copy()
        out["timestamp"] = timestamp_from_train(out)
        out["H_residual_moe"] = pred_res
        out["H_direct_moe"] = pred_dir
        out["H_fusion_moe"] = 0.35 * pred_res + 0.65 * pred_dir
        out = add_risk_features(out, "timestamp")
        out["absolute_fusion_error"] = (out["H_fusion_moe"] - out["H_F_MDS"]).abs()
        parts.append(out)
        audits.append(
            {
                "held_site": held,
                "source_sites": sorted(tr["site_id"].unique().tolist()),
                "train_n": int(len(tr)),
                "test_n": int(len(te)),
                "state_columns": state_cols,
                "domain_column_count": len(domain_cols),
                "weight_min": float(weights.min()),
                "weight_median": float(np.median(weights)),
                "weight_max": float(weights.max()),
            }
        )
        print("BASE LOSO", held, metric(out["H_F_MDS"], out["H_fusion_moe"]), flush=True)
    return pd.concat(parts, ignore_index=True), audits


def risk_params(seed: int) -> dict:
    return {
        "objective": "quantile", "alpha": 0.80, "n_estimators": 320,
        "learning_rate": 0.04, "num_leaves": 24, "min_child_samples": 250,
        "subsample": 0.85, "colsample_bytree": 0.90, "reg_lambda": 10.0,
        "random_state": seed, "n_jobs": -1, "verbosity": -1,
    }


def site_equal_weights(site: pd.Series) -> np.ndarray:
    counts = site.value_counts()
    total, n_sites = len(site), len(counts)
    return site.map({s: total / (n_sites * n) for s, n in counts.items()}).to_numpy(float)


def prepare_external_features(tests: dict[str, pd.DataFrame]) -> pd.DataFrame:
    parts = []
    for station, frame in tests.items():
        if station not in EXTERNAL_SITES:
            continue
        out = frame.copy()
        out["site_id"] = station
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = add_risk_features(out, "timestamp")
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def fit_matched_risk(oof: pd.DataFrame, external: pd.DataFrame):
    oof_score = np.full(len(oof), np.nan)
    external_scores, audits = [], []
    for fold, held in enumerate(SITES):
        tr = oof["site_id"].ne(held)
        te = ~tr
        model = lgb.LGBMRegressor(**risk_params(20261301 + fold))
        model.fit(
            oof.loc[tr, RISK_FEATURES], oof.loc[tr, "absolute_fusion_error"],
            sample_weight=site_equal_weights(oof.loc[tr, "site_id"]),
        )
        oof_score[te.to_numpy()] = np.clip(model.predict(oof.loc[te, RISK_FEATURES]), 0, None)
        external_scores.append(np.clip(model.predict(external[RISK_FEATURES]), 0, None))
        audits.append({"held_site": held, "risk_train_n": int(tr.sum()), "risk_test_n": int(te.sum())})
    if not np.isfinite(oof_score).all():
        raise RuntimeError("Missing matched risk OOF scores")
    return oof_score, np.mean(np.vstack(external_scores), axis=0), audits


def load_external_predictions() -> pd.DataFrame:
    cols = [
        "timestamp", "station", "strategy", "H_F_MDS", "H_PMOST_iterative",
        "H_residual_state_x_domain", "H_direct_state_x_domain",
        "H_fusion_fixed_state_x_domain",
    ]
    pred = pd.read_csv(MOE_PRED_FILE, usecols=cols)
    pred = pred[pred["strategy"].eq("all_cro6")].copy()
    pred["timestamp"] = pd.to_datetime(pred["timestamp"], errors="coerce")
    return pred.rename(
        columns={
            "station": "site_id",
            "H_residual_state_x_domain": "H_residual_moe",
            "H_direct_state_x_domain": "H_direct_moe",
            "H_fusion_fixed_state_x_domain": "H_fusion_moe",
        }
    )


def metric_table(frame: pd.DataFrame, score_col: str, threshold: float, dataset: str) -> pd.DataFrame:
    rows = []
    scopes = {"full": np.ones(len(frame), dtype=bool), "reliable_q80": frame[score_col].le(threshold).to_numpy()}
    for scope, mask in scopes.items():
        for site in ["pooled", *sorted(frame["site_id"].unique())]:
            use = mask if site == "pooled" else mask & frame["site_id"].eq(site).to_numpy()
            denom = len(frame) if site == "pooled" else frame["site_id"].eq(site).sum()
            for model, col in [
                ("PMOST baseline", "H_PMOST_iterative"),
                ("Residual path", "H_residual_moe"),
                ("Direct path", "H_direct_moe"),
                ("Fusion output", "H_fusion_moe"),
            ]:
                row = metric(frame.loc[use, "H_F_MDS"], frame.loc[use, col])
                row.update(dataset=dataset, scope=scope, station=site, model=model,
                           coverage=float(use.sum() / denom), threshold=float(threshold))
                rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("LOAD 129 FEATURE DATA", flush=True)
    train, tests, features, _, _ = moe.fast.full.prepare_data_with_highres()
    features = list(dict.fromkeys(features))
    print("FIT MATCHED BASE OOF", flush=True)
    oof, base_audit = fit_loso_moe(train, features)
    external_features = prepare_external_features(tests)
    print("FIT MATCHED RISK", flush=True)
    oof_score, external_score, risk_audit = fit_matched_risk(oof, external_features)
    threshold = float(np.quantile(oof_score, 0.80))
    oof["matched_risk_score"] = oof_score

    external_pred = load_external_predictions()
    external_score_frame = external_features[["site_id", "timestamp"]].copy()
    external_score_frame["matched_risk_score"] = external_score
    external = external_pred.merge(
        external_score_frame, on=["site_id", "timestamp"], how="inner", validate="one_to_one"
    )

    internal_metrics = metric_table(oof, "matched_risk_score", threshold, "CRO-6_LOSO")
    external_metrics = metric_table(external, "matched_risk_score", threshold, "external3")
    metrics = pd.concat([internal_metrics, external_metrics], ignore_index=True)
    keep_oof = [
        "site_id", "TIMESTAMP_START", "timestamp", "H_F_MDS", "H_PMOST_iterative",
        "H_residual_moe", "H_direct_moe", "H_fusion_moe", "matched_risk_score",
    ]
    oof[keep_oof].to_csv(OUT_DIR / "cro6_moe_matched_oof_predictions.csv", index=False)
    external.to_csv(OUT_DIR / "external3_moe_matched_predictions.csv", index=False)
    metrics.to_csv(OUT_DIR / "moe_matched_q80_metrics.csv", index=False)
    (OUT_DIR / "moe_matched_q80_audit.json").write_text(
        json.dumps(
            {
                "model": "all_cro6 state_x_domain weighting, residual/direct/fixed fusion 0.35",
                "primary_output": "Fusion output",
                "time_scale": "half-hour",
                "reliability_target": "absolute fusion OOF H error",
                "reliability_features": RISK_FEATURES,
                "threshold_quantile": 0.80,
                "threshold": threshold,
                "external_H_used_for_training_or_threshold": False,
                "base_folds": base_audit,
                "risk_folds": risk_audit,
            },
            indent=2,
        ), encoding="utf-8"
    )
    print("THRESHOLD", threshold, flush=True)
    print(metrics[(metrics["model"].eq("Fusion output"))].to_string(index=False), flush=True)
    print("WROTE", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
