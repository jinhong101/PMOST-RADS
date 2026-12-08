"""Compare CRO-6-fixed and target-history reliability rules externally.

The H model is the unweighted residual/direct dual-path model. Reliability
models, eight flux-regime boundaries, and within-regime q80 risk thresholds
for the fixed rule are learned only from strict CRO-6 leave-one-site-out
predictions. No external-site H is used for model fitting or rule definition.
"""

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
OUT_DIR = output_root() / "156_external3_cro6_fixed_reliability"
EXTERNAL_SITES = ["DE-RuS", "FR-Aur", "FR-EM2"]
N_BINS = 8
RETAIN_FRACTION = 0.80


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


annual = import_module(
    AGENT_DIR / "run_external3_annual_forward_adaptation.py",
    "annual_forward_for_fixed_reliability",
)
matched = import_module(
    AGENT_DIR / "run_moe_matched_q80_reliability.py",
    "matched_risk_for_fixed_reliability",
)
moe = annual.moe


def fit_unweighted_loso(
    train: pd.DataFrame, features: list[str]
) -> tuple[pd.DataFrame, list[dict]]:
    parts = []
    audits = []
    for fold, held in enumerate(matched.SITES):
        tr = train.loc[train["site_id"].ne(held)].copy()
        te = train.loc[train["site_id"].eq(held)].copy()
        weights = np.ones(len(tr), dtype=float)
        pred_res = moe.fit_pred_weighted(
            tr,
            te,
            features,
            "residual_iterative",
            True,
            weights,
            20262101 + fold,
        )
        pred_dir = moe.fit_pred_weighted(
            tr,
            te,
            features,
            "H_F_MDS",
            False,
            weights,
            20262201 + fold,
        )
        out = te.copy()
        out["timestamp"] = matched.timestamp_from_train(out)
        out["H_residual_unweighted"] = pred_res
        out["H_direct_unweighted"] = pred_dir
        out["H_fusion_unweighted"] = 0.35 * pred_res + 0.65 * pred_dir
        out = matched.add_risk_features(out, "timestamp")
        out["absolute_fusion_error"] = (
            out["H_fusion_unweighted"] - out["H_F_MDS"]
        ).abs()
        parts.append(out)
        fold_metric = annual.metric(out["H_F_MDS"], out["H_fusion_unweighted"])
        audits.append(
            {
                "held_site": held,
                "train_n": len(tr),
                "test_n": len(te),
                **fold_metric,
            }
        )
        print("CRO6 UNWEIGHTED LOSO", held, fold_metric, flush=True)
    return pd.concat(parts, ignore_index=True), audits


def fit_nested_risk_models(
    oof: pd.DataFrame,
) -> tuple[np.ndarray, list[lgb.LGBMRegressor], list[dict]]:
    oof_score = np.full(len(oof), np.nan)
    models = []
    audits = []
    for fold, held in enumerate(matched.SITES):
        train_mask = oof["site_id"].ne(held)
        test_mask = ~train_mask
        model = lgb.LGBMRegressor(**matched.risk_params(20262301 + fold))
        model.fit(
            oof.loc[train_mask, matched.RISK_FEATURES],
            oof.loc[train_mask, "absolute_fusion_error"],
            sample_weight=matched.site_equal_weights(
                oof.loc[train_mask, "site_id"]
            ),
        )
        oof_score[test_mask.to_numpy()] = np.clip(
            model.predict(oof.loc[test_mask, matched.RISK_FEATURES]), 0, None
        )
        models.append(model)
        audits.append(
            {
                "held_site": held,
                "risk_train_n": int(train_mask.sum()),
                "risk_test_n": int(test_mask.sum()),
            }
        )
    if not np.isfinite(oof_score).all():
        raise RuntimeError("Missing CRO-6 nested out-of-fold risk scores")
    return oof_score, models, audits


def predict_risk(
    frame: pd.DataFrame, models: list[lgb.LGBMRegressor]
) -> np.ndarray:
    scores = [
        np.clip(model.predict(frame[matched.RISK_FEATURES]), 0, None)
        for model in models
    ]
    return np.mean(np.vstack(scores), axis=0)


def learn_rule(
    h_prediction: pd.Series, risk_score: pd.Series
) -> tuple[np.ndarray, dict[int, float]]:
    edges = np.unique(
        np.quantile(h_prediction.to_numpy(float), np.linspace(0, 1, N_BINS + 1))
    )
    if len(edges) != N_BINS + 1:
        raise RuntimeError(f"Expected {N_BINS + 1} unique flux edges, got {len(edges)}")
    edges[0], edges[-1] = -np.inf, np.inf
    bins = np.digitize(h_prediction.to_numpy(float), edges[1:-1])
    thresholds = {
        int(regime): float(
            np.quantile(risk_score.to_numpy(float)[bins == regime], RETAIN_FRACTION)
        )
        for regime in range(N_BINS)
    }
    return edges, thresholds


def apply_rule(
    frame: pd.DataFrame,
    h_column: str,
    score_column: str,
    edges: np.ndarray,
    thresholds: dict[int, float],
    prefix: str,
) -> pd.DataFrame:
    out = frame.copy()
    bins = np.digitize(out[h_column].to_numpy(float), edges[1:-1])
    threshold = np.array([thresholds[int(regime)] for regime in bins])
    out[f"{prefix}_flux_regime_bin"] = bins
    out[f"{prefix}_risk_threshold"] = threshold
    out[f"{prefix}_reliability_flag_q80"] = (
        out[score_column].to_numpy(float) <= threshold
    ).astype(int)
    return out


def add_h_predictions(
    frame: pd.DataFrame,
    residual_model: lgb.LGBMRegressor,
    direct_model: lgb.LGBMRegressor,
    features: list[str],
) -> pd.DataFrame:
    out = frame.copy()
    out["H_residual_unweighted"] = (
        out["H_PMOST_iterative"].to_numpy(float)
        + residual_model.predict(out[features])
    )
    out["H_direct_unweighted"] = direct_model.predict(out[features])
    out["H_fusion_unweighted"] = (
        0.35 * out["H_residual_unweighted"]
        + 0.65 * out["H_direct_unweighted"]
    )
    return out


def metric_table(frame: pd.DataFrame) -> pd.DataFrame:
    scopes = {
        "full": np.ones(len(frame), dtype=bool),
        "cro6_fixed_rule": frame["cro6_fixed_reliability_flag_q80"].eq(1).to_numpy(),
        "target_history_rule": frame[
            "target_history_reliability_flag_q80"
        ].eq(1).to_numpy(),
    }
    rows = []
    for scope, scope_mask in scopes.items():
        for station in [*EXTERNAL_SITES, "pooled"]:
            station_mask = (
                np.ones(len(frame), dtype=bool)
                if station == "pooled"
                else frame["site_id"].eq(station).to_numpy()
            )
            use = scope_mask & station_mask
            row = annual.metric(
                frame.loc[use, "H_F_MDS"],
                frame.loc[use, "H_fusion_unweighted"],
            )
            row.update(
                scope=scope,
                station=station,
                coverage=float(use.sum() / station_mask.sum()),
            )
            rows.append(row)
    return pd.DataFrame(rows)


def macro_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope, group in metrics.loc[metrics["station"].ne("pooled")].groupby(
        "scope", sort=False
    ):
        rows.append(
            {
                "scope": scope,
                "station_macro_R2": float(group["R2"].mean()),
                "station_macro_RMSE": float(group["RMSE"].mean()),
                "station_macro_MAE": float(group["MAE"].mean()),
                "station_macro_Bias": float(group["Bias"].mean()),
                "mean_coverage": float(group["coverage"].mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("LOAD CRO6 AND EXTERNAL FEATURES", flush=True)
    source_train, _, features, _, hr_cols = annual.highres.prepare_data_with_highres()
    features = list(dict.fromkeys(features))
    raw_tests = annual.prepare_unfilled_external(source_train, features, hr_cols)

    print("FIT CRO6 UNWEIGHTED LOSO H MODELS", flush=True)
    oof, h_audit = fit_unweighted_loso(source_train, features)
    print("FIT CRO6 NESTED RISK MODELS", flush=True)
    oof_score, risk_models, risk_audit = fit_nested_risk_models(oof)
    oof["cro6_nested_risk_score"] = oof_score
    fixed_edges, fixed_thresholds = learn_rule(
        oof["H_fusion_unweighted"], oof["cro6_nested_risk_score"]
    )
    oof = apply_rule(
        oof,
        "H_fusion_unweighted",
        "cro6_nested_risk_score",
        fixed_edges,
        fixed_thresholds,
        "cro6_fixed",
    )
    oof[
        [
            "site_id",
            "TIMESTAMP_START",
            "timestamp",
            "H_F_MDS",
            "H_PMOST_iterative",
            "H_residual_unweighted",
            "H_direct_unweighted",
            "H_fusion_unweighted",
            "cro6_nested_risk_score",
            "cro6_fixed_flux_regime_bin",
            "cro6_fixed_risk_threshold",
            "cro6_fixed_reliability_flag_q80",
        ]
    ].to_csv(OUT_DIR / "cro6_unweighted_oof_fixed_rule.csv", index=False)

    print("FIT FINAL UNWEIGHTED H MODELS", flush=True)
    residual_model = lgb.LGBMRegressor(**moe.model_params(20261001))
    direct_model = lgb.LGBMRegressor(**moe.model_params(20261011))
    residual_model.fit(source_train[features], source_train["residual_iterative"])
    direct_model.fit(source_train[features], source_train["H_F_MDS"])

    prediction_parts = []
    annual_audit = []
    for station in EXTERNAL_SITES:
        raw = raw_tests[station].copy()
        years = sorted(raw["timestamp"].dt.year.dropna().astype(int).unique())
        print("EXTERNAL", station, "YEARS", years, flush=True)
        for prediction_year in years[1:]:
            cutoff = pd.Timestamp(prediction_year, 1, 1)
            calibration_raw = raw.loc[raw["timestamp"].lt(cutoff)].copy()
            prediction_raw = raw.loc[
                raw["timestamp"].dt.year.eq(prediction_year)
            ].copy()
            if prediction_raw.empty:
                continue
            calibration, prediction = annual.fill_target_from_history(
                source_train,
                calibration_raw,
                prediction_raw,
                features,
                hr_cols,
            )
            calibration = add_h_predictions(
                calibration, residual_model, direct_model, features
            )
            prediction = add_h_predictions(
                prediction, residual_model, direct_model, features
            )
            calibration = matched.add_risk_features(calibration, "timestamp")
            prediction = matched.add_risk_features(prediction, "timestamp")
            calibration["cro6_risk_score"] = predict_risk(
                calibration, risk_models
            )
            prediction["cro6_risk_score"] = predict_risk(prediction, risk_models)

            prediction = apply_rule(
                prediction,
                "H_fusion_unweighted",
                "cro6_risk_score",
                fixed_edges,
                fixed_thresholds,
                "cro6_fixed",
            )
            history_edges, history_thresholds = learn_rule(
                calibration["H_fusion_unweighted"],
                calibration["cro6_risk_score"],
            )
            prediction = apply_rule(
                prediction,
                "H_fusion_unweighted",
                "cro6_risk_score",
                history_edges,
                history_thresholds,
                "target_history",
            )
            prediction["prediction_year"] = prediction_year
            prediction_parts.append(
                prediction[
                    [
                        "site_id",
                        "timestamp",
                        "prediction_year",
                        "H_F_MDS",
                        "H_PMOST_iterative",
                        "H_residual_unweighted",
                        "H_direct_unweighted",
                        "H_fusion_unweighted",
                        "cro6_risk_score",
                        "cro6_fixed_flux_regime_bin",
                        "cro6_fixed_risk_threshold",
                        "cro6_fixed_reliability_flag_q80",
                        "target_history_flux_regime_bin",
                        "target_history_risk_threshold",
                        "target_history_reliability_flag_q80",
                    ]
                ]
            )
            annual_audit.append(
                {
                    "site_id": station,
                    "prediction_year": prediction_year,
                    "calibration_start": calibration["timestamp"].min(),
                    "calibration_end": calibration["timestamp"].max(),
                    "prediction_start": prediction["timestamp"].min(),
                    "prediction_end": prediction["timestamp"].max(),
                    "prediction_n": len(prediction),
                    "cro6_fixed_coverage": float(
                        prediction["cro6_fixed_reliability_flag_q80"].mean()
                    ),
                    "target_history_coverage": float(
                        prediction["target_history_reliability_flag_q80"].mean()
                    ),
                    "future_boundary_ok": bool(
                        calibration["timestamp"].max()
                        < prediction["timestamp"].min()
                    ),
                }
            )
            print(
                "DONE",
                station,
                prediction_year,
                "fixed_cov",
                round(
                    float(
                        prediction["cro6_fixed_reliability_flag_q80"].mean()
                    ),
                    4,
                ),
                "history_cov",
                round(
                    float(
                        prediction["target_history_reliability_flag_q80"].mean()
                    ),
                    4,
                ),
                flush=True,
            )

    external = pd.concat(prediction_parts, ignore_index=True)
    external.to_csv(
        OUT_DIR / "external3_fixed_vs_history_reliability_predictions.csv",
        index=False,
    )
    audit = pd.DataFrame(annual_audit)
    audit.to_csv(
        OUT_DIR / "external3_fixed_vs_history_reliability_audit.csv",
        index=False,
    )
    metrics = metric_table(external)
    metrics.to_csv(
        OUT_DIR / "external3_fixed_vs_history_reliability_metrics.csv",
        index=False,
    )
    summary = macro_summary(metrics)
    summary.to_csv(
        OUT_DIR / "external3_fixed_vs_history_reliability_macro.csv",
        index=False,
    )

    manifest = {
        "experiment": "CRO-6-fixed versus target-history reliability",
        "H_model": "unweighted residual/direct LightGBM, fixed fusion 0.35/0.65",
        "risk_target": "absolute unweighted-fusion H error",
        "risk_training": "strict nested CRO-6 leave-one-site-out",
        "fixed_rule_training": "pooled CRO-6 out-of-fold H predictions and risk scores only",
        "fixed_flux_bins": N_BINS,
        "fixed_retain_quantile": RETAIN_FRACTION,
        "fixed_edges": [
            None if not np.isfinite(value) else float(value)
            for value in fixed_edges
        ],
        "fixed_thresholds": fixed_thresholds,
        "cro6_oof_coverage": float(
            oof["cro6_fixed_reliability_flag_q80"].mean()
        ),
        "external_H_used_for_training_or_rule_definition": False,
        "n_external_prediction_rows": len(external),
        "n_annual_folds": len(audit),
        "all_future_boundaries_valid": bool(audit["future_boundary_ok"].all()),
        "n_features": len(features),
        "H_loso_audit": h_audit,
        "risk_loso_audit": risk_audit,
    }
    (OUT_DIR / "external3_cro6_fixed_reliability_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("SUMMARY", flush=True)
    print(summary.to_string(index=False), flush=True)
    print("WROTE", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
