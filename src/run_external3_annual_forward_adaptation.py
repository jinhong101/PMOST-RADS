"""Strict annual-forward unlabeled adaptation for the three external ICOS sites.

For prediction year y, every target-domain statistic is estimated only from
target records earlier than 1 January y. Target H is used only for metrics.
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
OUT_DIR = output_root() / "154_external3_annual_forward_adaptation"
RETROSPECTIVE_DIR = (
    DATA_DIR / "136_moe_matched_q80_reliability" / "final_flux_stratified_q80"
)
EXTERNAL_SITES = ["DE-RuS", "FR-Aur", "FR-EM2"]
N_BINS = 8
RETAIN_FRACTION = 0.80


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


moe = import_module(AGENT_DIR / "run_external_domain_weighted_moe.py", "annual_moe")
highres = moe.fast.full


def prepare_unfilled_external(
    source_train: pd.DataFrame, features: list[str], hr_cols: list[str]
) -> dict[str, pd.DataFrame]:
    """Rebuild external inputs before target-site median filling."""
    soilwind = highres.soilwind
    cfg = json.loads(soilwind.CONFIG_FILE.read_text(encoding="utf-8"))
    base_features = cfg["features"]
    cro_modis_sample = pd.read_csv(soilwind.CRO6_MODIS, nrows=200)
    modis_cols = soilwind.src.aug.modis_feature_cols(cro_modis_sample)
    ext_modis = soilwind.src.aug.post.build_external_modis()

    _, external_hr_file = highres.require_highres_files()
    external_hr, external_hr_cols = highres.clean_highres(pd.read_csv(external_hr_file))
    usable_hr = sorted(set(hr_cols).intersection(external_hr_cols))

    tests: dict[str, pd.DataFrame] = {}
    for station in EXTERNAL_SITES:
        test = soilwind.src.aug.build_test_base(station, base_features)
        test = soilwind.src.aug.attach_modis_to_external(test, station, ext_modis)
        test = soilwind.attach_state_to_test(test, station)
        test = highres.attach_highres_to_test(
            test,
            station,
            external_hr[["station", "date", *usable_hr]],
        )
        test["site_id"] = station
        test["timestamp"] = pd.to_datetime(test["timestamp"], errors="coerce")
        for feature in features:
            if feature not in test:
                test[feature] = np.nan
        test = test.replace([np.inf, -np.inf], np.nan)
        test = test.dropna(subset=["timestamp", "H_F_MDS"]).sort_values("timestamp")
        tests[station] = test.reset_index(drop=True)

    # Source medians are the final fallback and never use external-site records.
    source_medians = source_train[features].median(numeric_only=True)
    for station, test in tests.items():
        for feature in usable_hr:
            test[feature] = pd.to_numeric(test[feature], errors="coerce").fillna(
                source_medians.get(feature, 0.0)
            )
        tests[station] = test
    return tests


def fill_target_from_history(
    source_train: pd.DataFrame,
    calibration_raw: pd.DataFrame,
    prediction_raw: pd.DataFrame,
    features: list[str],
    hr_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill target inputs with past-only medians, then source medians."""
    calibration = calibration_raw.copy()
    prediction = prediction_raw.copy()
    source_medians = source_train[features].median(numeric_only=True)

    # Recompute site-relative MODIS features from historical records only.
    # The raw MODIS tables contain full-period site ranks, which are not valid
    # for forward evaluation.
    for derived in features:
        if derived.endswith("_site_pct"):
            base = derived.removesuffix("_site_pct")
            if base not in calibration or base not in prediction:
                calibration[derived] = np.nan
                prediction[derived] = np.nan
                continue
            historical = pd.to_numeric(calibration[base], errors="coerce")
            finite = np.sort(historical.dropna().to_numpy(float))
            if len(finite) == 0:
                calibration[derived] = np.nan
                prediction[derived] = np.nan
                continue
            calibration[derived] = historical.rank(method="average", pct=True)
            current = pd.to_numeric(prediction[base], errors="coerce").to_numpy(float)
            rank = np.searchsorted(finite, current, side="right") / len(finite)
            rank[~np.isfinite(current)] = np.nan
            prediction[derived] = rank
        elif derived.endswith("_site_z"):
            base = derived.removesuffix("_site_z")
            if base not in calibration or base not in prediction:
                calibration[derived] = np.nan
                prediction[derived] = np.nan
                continue
            historical = pd.to_numeric(calibration[base], errors="coerce")
            center = float(historical.mean())
            scale = float(historical.std())
            if not np.isfinite(center) or not np.isfinite(scale) or scale <= 0:
                calibration[derived] = np.nan
                prediction[derived] = np.nan
                continue
            calibration[derived] = (historical - center) / scale
            prediction[derived] = (
                pd.to_numeric(prediction[base], errors="coerce") - center
            ) / scale

    historical_medians = calibration[features].median(numeric_only=True)
    hr_set = set(hr_cols)
    for feature in features:
        source_value = source_medians.get(feature, 0.0)
        if not np.isfinite(source_value):
            source_value = 0.0
        if feature in hr_set:
            fill_value = source_value
        else:
            fill_value = historical_medians.get(feature, source_value)
            if not np.isfinite(fill_value):
                fill_value = source_value
        calibration[feature] = pd.to_numeric(calibration[feature], errors="coerce").fillna(fill_value)
        prediction[feature] = pd.to_numeric(prediction[feature], errors="coerce").fillna(fill_value)
    return calibration, prediction


def fit_two_paths(
    train: pd.DataFrame,
    prediction_frames: list[pd.DataFrame],
    features: list[str],
    weights: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    residual_model = lgb.LGBMRegressor(**moe.model_params(20261001))
    direct_model = lgb.LGBMRegressor(**moe.model_params(20261011))
    residual_model.fit(train[features], train["residual_iterative"], sample_weight=weights)
    direct_model.fit(train[features], train["H_F_MDS"], sample_weight=weights)
    outputs = []
    for frame in prediction_frames:
        residual = frame["H_PMOST_iterative"].to_numpy(float) + residual_model.predict(frame[features])
        direct = direct_model.predict(frame[features])
        fusion = 0.35 * residual + 0.65 * direct
        outputs.append((residual, direct, fusion))
    return outputs


def reliability_calibration(frame: pd.DataFrame) -> tuple[np.ndarray, dict[int, float]]:
    quantiles = np.quantile(frame["H_fusion_moe"], np.linspace(0, 1, N_BINS + 1))
    edges = np.unique(quantiles)
    if len(edges) < 3:
        raise RuntimeError("Insufficient unique historical H predictions for reliability calibration")
    edges[0], edges[-1] = -np.inf, np.inf
    bins = np.digitize(frame["H_fusion_moe"], edges[1:-1])
    thresholds = {}
    for regime in np.unique(bins):
        values = frame.loc[bins == regime, "matched_risk_score"]
        thresholds[int(regime)] = float(np.quantile(values, RETAIN_FRACTION))
    return edges, thresholds


def apply_historical_reliability(
    frame: pd.DataFrame, edges: np.ndarray, thresholds: dict[int, float]
) -> pd.DataFrame:
    out = frame.copy()
    out["flux_regime_bin"] = np.digitize(out["H_fusion_moe"], edges[1:-1])
    out["historical_risk_threshold"] = out["flux_regime_bin"].map(thresholds)
    out["reliability_flag_q80"] = (
        out["matched_risk_score"] <= out["historical_risk_threshold"]
    ).astype(int)
    return out


def metric(obs, pred) -> dict:
    x = pd.to_numeric(obs, errors="coerce").to_numpy(float)
    y = pd.to_numeric(pred, errors="coerce").to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    error = y - x
    return {
        "n": int(len(x)),
        "R2": float(1.0 - np.sum(error**2) / np.sum((x - x.mean()) ** 2)),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(np.abs(error))),
        "Bias": float(np.mean(error)),
    }


def metric_table(frame: pd.DataFrame, setting: str) -> pd.DataFrame:
    rows = []
    scopes = {
        "full": np.ones(len(frame), dtype=bool),
        "regular_use": frame["reliability_flag_q80"].eq(1).to_numpy(),
    }
    for scope, scope_mask in scopes.items():
        for station in ["pooled", *EXTERNAL_SITES]:
            station_mask = np.ones(len(frame), dtype=bool) if station == "pooled" else frame["site_id"].eq(station).to_numpy()
            use = scope_mask & station_mask
            denominator = int(station_mask.sum())
            for model, column in [
                ("PMOST baseline", "H_PMOST_iterative"),
                ("Residual path", "H_residual_moe"),
                ("Direct path", "H_direct_moe"),
                ("Fusion output", "H_fusion_moe"),
            ]:
                row = metric(frame.loc[use, "H_F_MDS"], frame.loc[use, column])
                row.update(
                    setting=setting,
                    scope=scope,
                    station=station,
                    model=model,
                    coverage=float(use.sum() / denominator),
                )
                rows.append(row)
    return pd.DataFrame(rows)


def macro_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    selected = metrics.loc[
        metrics["model"].eq("Fusion output") & metrics["station"].ne("pooled")
    ]
    rows = []
    for (setting, scope), group in selected.groupby(["setting", "scope"], sort=False):
        rows.append(
            {
                "setting": setting,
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
    print("LOAD SOURCE AND RAW EXTERNAL INPUTS", flush=True)
    source_train, _, features, _, hr_cols = highres.prepare_data_with_highres()
    features = list(dict.fromkeys(features))
    raw_tests = prepare_unfilled_external(source_train, features, hr_cols)

    retrospective = pd.read_csv(
        RETROSPECTIVE_DIR / "external3_halfhour_h_q80_predictions.csv"
    )
    retrospective["timestamp"] = pd.to_datetime(retrospective["timestamp"], errors="coerce")
    score_lookup = retrospective[["site_id", "timestamp", "matched_risk_score"]].copy()

    prediction_parts = []
    audit_rows = []
    for site_index, station in enumerate(EXTERNAL_SITES):
        raw = raw_tests[station].merge(
            score_lookup.loc[score_lookup["site_id"].eq(station)],
            on=["site_id", "timestamp"],
            how="inner",
            validate="one_to_one",
        )
        years = sorted(raw["timestamp"].dt.year.dropna().astype(int).unique())
        if len(years) < 2:
            raise RuntimeError(f"{station} has fewer than two usable years")
        print("SITE", station, "YEARS", years, flush=True)

        for prediction_year in years[1:]:
            cutoff = pd.Timestamp(prediction_year, 1, 1)
            calibration_raw = raw.loc[raw["timestamp"].lt(cutoff)].copy()
            prediction_raw = raw.loc[raw["timestamp"].dt.year.eq(prediction_year)].copy()
            if prediction_raw.empty:
                continue
            calibration, prediction = fill_target_from_history(
                source_train, calibration_raw, prediction_raw, features, hr_cols
            )

            state_cols = moe.usable_cols(source_train, calibration, moe.STATE_COLS, max_missing=0.50)
            domain_candidates = [c for c in features if c.startswith(("hr_", "met_"))] + state_cols
            domain_cols = moe.usable_cols(
                source_train,
                calibration,
                list(dict.fromkeys(domain_candidates)),
                max_missing=0.95,
            )
            state_weights = moe.state_similarity_weights(
                source_train, calibration, state_cols, gamma=1.6
            )
            domain_weights = moe.domain_classifier_weights(
                source_train, calibration, domain_cols
            )
            weights = np.clip(state_weights * domain_weights, 0.15, 6.0)
            weights = weights / np.mean(weights)

            calibration_output, prediction_output = fit_two_paths(
                source_train,
                [calibration, prediction],
                features,
                weights,
            )
            calibration = calibration.copy()
            prediction = prediction.copy()
            calibration["H_residual_moe"] = calibration_output[0]
            calibration["H_direct_moe"] = calibration_output[1]
            calibration["H_fusion_moe"] = calibration_output[2]
            prediction["H_residual_moe"] = prediction_output[0]
            prediction["H_direct_moe"] = prediction_output[1]
            prediction["H_fusion_moe"] = prediction_output[2]

            edges, thresholds = reliability_calibration(calibration)
            prediction = apply_historical_reliability(prediction, edges, thresholds)
            prediction["prediction_year"] = prediction_year
            prediction["calibration_start"] = calibration["timestamp"].min()
            prediction["calibration_end"] = calibration["timestamp"].max()
            prediction["calibration_n"] = len(calibration)
            prediction_parts.append(
                prediction[
                    [
                        "site_id", "timestamp", "prediction_year",
                        "calibration_start", "calibration_end", "calibration_n",
                        "H_F_MDS", "H_PMOST_iterative", "H_residual_moe",
                        "H_direct_moe", "H_fusion_moe", "matched_risk_score",
                        "flux_regime_bin", "historical_risk_threshold",
                        "reliability_flag_q80",
                    ]
                ]
            )
            audit_rows.append(
                {
                    "site_id": station,
                    "prediction_year": prediction_year,
                    "calibration_start": calibration["timestamp"].min(),
                    "calibration_end": calibration["timestamp"].max(),
                    "prediction_start": prediction["timestamp"].min(),
                    "prediction_end": prediction["timestamp"].max(),
                    "calibration_n": len(calibration),
                    "prediction_n": len(prediction),
                    "coverage": float(prediction["reliability_flag_q80"].mean()),
                    "future_boundary_ok": bool(calibration["timestamp"].max() < prediction["timestamp"].min()),
                    "state_columns": ",".join(state_cols),
                    "domain_column_count": len(domain_cols),
                    "weight_min": float(weights.min()),
                    "weight_median": float(np.median(weights)),
                    "weight_max": float(weights.max()),
                    "flux_edges": json.dumps([None if not np.isfinite(v) else float(v) for v in edges]),
                    "risk_thresholds": json.dumps(thresholds),
                }
            )
            print(
                "DONE", station, prediction_year,
                "calibration_n", len(calibration),
                "prediction_n", len(prediction),
                "coverage", round(float(prediction["reliability_flag_q80"].mean()), 4),
                flush=True,
            )

    forward = pd.concat(prediction_parts, ignore_index=True)
    forward.to_csv(OUT_DIR / "external3_annual_forward_predictions.csv", index=False)
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(OUT_DIR / "external3_annual_forward_audit.csv", index=False)

    forward_metrics = metric_table(forward, "annual_forward_expanding")
    keys = forward[["site_id", "timestamp"]].drop_duplicates()
    retrospective_matched = retrospective.merge(
        keys, on=["site_id", "timestamp"], how="inner", validate="one_to_one"
    )
    retrospective_metrics = metric_table(retrospective_matched, "full_period_retrospective")
    all_metrics = pd.concat([forward_metrics, retrospective_metrics], ignore_index=True)
    all_metrics.to_csv(OUT_DIR / "external3_annual_forward_metrics.csv", index=False)
    summary = macro_summary(all_metrics)
    summary.to_csv(OUT_DIR / "external3_annual_forward_comparison_summary.csv", index=False)

    yearly_rows = []
    for (station, year), group in forward.groupby(["site_id", "prediction_year"]):
        for scope, mask in {
            "full": np.ones(len(group), dtype=bool),
            "regular_use": group["reliability_flag_q80"].eq(1).to_numpy(),
        }.items():
            row = metric(group.loc[mask, "H_F_MDS"], group.loc[mask, "H_fusion_moe"])
            row.update(
                site_id=station,
                prediction_year=int(year),
                scope=scope,
                coverage=float(mask.mean()),
            )
            yearly_rows.append(row)
    pd.DataFrame(yearly_rows).to_csv(
        OUT_DIR / "external3_annual_forward_yearly_metrics.csv", index=False
    )

    audit_payload = {
        "experiment": "strict annual-forward expanding-window unlabeled adaptation",
        "source_labeled_sites": sorted(source_train["site_id"].unique().tolist()),
        "external_sites": EXTERNAL_SITES,
        "first_site_year": "calibration only; evaluation starts from second usable year",
        "target_H_used_for_adaptation_or_reliability": False,
        "target_statistics": "records strictly earlier than prediction year",
        "target_missing_fill": "past target median, then CRO-6 median; high-resolution features use CRO-6 median",
        "target_site_relative_features": "MODIS site percentiles and z-scores recomputed from records strictly earlier than prediction year",
        "risk_model": "fixed nested CRO-6 LOSO risk scores from experiment 136",
        "reliability": "historical H-prediction bins and historical within-bin q80 risk thresholds",
        "all_future_boundaries_valid": bool(audit["future_boundary_ok"].all()),
        "n_features": len(features),
        "n_prediction_rows": len(forward),
    }
    (OUT_DIR / "external3_annual_forward_manifest.json").write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("SUMMARY", flush=True)
    print(summary.to_string(index=False), flush=True)
    print("WROTE", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
