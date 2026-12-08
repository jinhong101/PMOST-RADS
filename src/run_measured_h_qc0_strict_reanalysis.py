"""Measured-H primary reanalysis for the PMOST-RADS manuscript.

Primary analysis:
  * H_F_MDS_QC == 0 is required for every H-model target, risk-model target,
    calibration distribution, threshold, and evaluation record.
  * CRO-6 reliability uses strict two-level site exclusion.
  * External ICOS sites never contribute H labels to model or rule fitting.

Sensitivity analyses:
  * H_F_MDS_QC in {0, 1}.
  * H_F_MDS_QC == 0 plus G/TA/SW_IN input-quality flags in {0, 1}.

The script writes to a new result directory and never overwrites legacy results.
"""

from __future__ import annotations
from package_paths import data_root, output_root

import importlib.metadata
import importlib.util
import json
import platform
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


DATA_DIR = data_root()
AGENT_DIR = Path(__file__).resolve().parent
OUT_DIR = output_root() / "163_measured_h_qc0_strict_reanalysis"
SITES = ["DE-Geb", "DE-Kli", "US-CRT", "US-Ne1", "US-Ne2", "US-Ne3"]
EXTERNAL_SITES = ["DE-RuS", "FR-Aur", "FR-EM2"]
MEAD_SITES = ["US-Ne1", "US-Ne2", "US-Ne3"]
QC_COLUMNS = [
    "H_F_MDS_QC",
    "G_F_MDS_QC",
    "TA_F_MDS_QC",
    "SW_IN_F_QC",
    "PA_F_QC",
    "WS_F_QC",
]
CORE_INPUT_QC_COLUMNS = ["G_F_MDS_QC", "TA_F_MDS_QC", "SW_IN_F_QC"]
FLAG = "cro6_percentile_reliability_flag_q85"
RANDOM_REPEATS = 500

EXTERNAL_RAW = {
    "DE-RuS": DATA_DIR
    / "ICOS"
    / "DE-RuS"
    / "ICOSETC_DE-RuS_ARCHIVE_L2"
    / "ICOSETC_DE-RuS_FLUXNET_HH_L2.csv",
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
}


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


core = import_module(
    AGENT_DIR / "run_cro6_percentile_normalized_reliability.py",
    "measured_h_scheme_a",
)
downstream = import_module(
    AGENT_DIR / "run_percentile_normalized_downstream_and_figures.py",
    "measured_h_downstream",
)
fixed = core.fixed
moe = core.moe
matched = core.matched


# Make the documented row-subsampling fraction effective in LightGBM.
_legacy_model_params = moe.model_params
_legacy_risk_params = matched.risk_params


def corrected_model_params(seed: int) -> dict:
    params = dict(_legacy_model_params(seed))
    params["subsample_freq"] = 1
    return params


def corrected_risk_params(seed: int) -> dict:
    params = dict(_legacy_risk_params(seed))
    params["subsample_freq"] = 1
    return params


moe.model_params = corrected_model_params
matched.risk_params = corrected_risk_params


def timestamp_key(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(12)
    return text.str[:12]


def read_qc_table(path: Path, site: str) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns.tolist()
    if "TIMESTAMP_START" not in header:
        raise RuntimeError(f"TIMESTAMP_START missing from {path}")
    columns = ["TIMESTAMP_START", *[c for c in QC_COLUMNS if c in header]]
    table = pd.read_csv(path, usecols=columns, na_values=[-9999, "-9999"])
    table["timestamp_key_qc"] = timestamp_key(table["TIMESTAMP_START"])
    table["site_id"] = site
    table = table.drop(columns=["TIMESTAMP_START"])
    if table.duplicated(["site_id", "timestamp_key_qc"]).any():
        raise RuntimeError(f"Duplicate QC timestamps in {path}")
    return table


def attach_cro6_qc(train: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for site in SITES:
        raw = moe.fast.full.soilwind.cro_raw_file(site)
        parts.append(read_qc_table(raw, site))
    qc = pd.concat(parts, ignore_index=True)
    out = train.copy()
    out["timestamp_key_qc"] = timestamp_key(out["TIMESTAMP_START"])
    for column in QC_COLUMNS:
        if column in out:
            out = out.drop(columns=column)
    out = out.merge(
        qc,
        on=["site_id", "timestamp_key_qc"],
        how="left",
        validate="one_to_one",
    )
    if out["H_F_MDS_QC"].isna().any():
        missing = int(out["H_F_MDS_QC"].isna().sum())
        raise RuntimeError(f"CRO-6 H QC merge left {missing} unmatched rows")
    return out.drop(columns=["timestamp_key_qc"])


def attach_external_qc(
    tests: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    output = {}
    for site in EXTERNAL_SITES:
        qc = read_qc_table(EXTERNAL_RAW[site], site)
        frame = tests[site].copy()
        frame["site_id"] = site
        frame["timestamp_key_qc"] = pd.to_datetime(
            frame["timestamp"], errors="coerce"
        ).dt.strftime("%Y%m%d%H%M")
        for column in QC_COLUMNS:
            if column in frame:
                frame = frame.drop(columns=column)
        frame = frame.merge(
            qc,
            on=["site_id", "timestamp_key_qc"],
            how="left",
            validate="one_to_one",
        )
        if frame["H_F_MDS_QC"].isna().any():
            missing = int(frame["H_F_MDS_QC"].isna().sum())
            raise RuntimeError(f"{site} H QC merge left {missing} unmatched rows")
        output[site] = frame.drop(columns=["timestamp_key_qc"])
    return output


def qc_distribution(
    frame: pd.DataFrame, dataset: str
) -> pd.DataFrame:
    rows = []
    for site, group in frame.groupby("site_id", sort=False):
        for column in QC_COLUMNS:
            if column not in group:
                continue
            values = pd.to_numeric(group[column], errors="coerce")
            for value, count in values.value_counts(dropna=False).sort_index().items():
                rows.append(
                    {
                        "dataset": dataset,
                        "site_id": site,
                        "quality_variable": column,
                        "quality_code": "missing" if pd.isna(value) else int(value),
                        "n": int(count),
                        "percent": 100.0 * count / len(group),
                        "sample_n": int(len(group)),
                    }
                )
    return pd.DataFrame(rows)


def filter_target_qc(
    train: pd.DataFrame,
    tests: dict[str, pd.DataFrame],
    allowed: set[int],
    require_input_qc: bool = False,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]:
    audit = []

    def select(frame: pd.DataFrame, label: str) -> pd.DataFrame:
        h_qc = pd.to_numeric(frame["H_F_MDS_QC"], errors="coerce")
        mask = h_qc.isin(allowed)
        if require_input_qc:
            for column in CORE_INPUT_QC_COLUMNS:
                if column not in frame:
                    raise RuntimeError(
                        f"{column} unavailable for strict input-QC sensitivity in {label}"
                    )
                qc = pd.to_numeric(frame[column], errors="coerce")
                mask &= qc.isin({0, 1})
        out = frame.loc[mask].copy().reset_index(drop=True)
        audit.append(
            {
                "dataset": label,
                "original_n": int(len(frame)),
                "retained_n": int(len(out)),
                "retained_percent": 100.0 * len(out) / len(frame),
                "allowed_H_QC": ",".join(map(str, sorted(allowed))),
                "require_G_TA_SW_QC_0_or_1": require_input_qc,
            }
        )
        return out

    train_out = select(train, "CRO-6")
    tests_out = {site: select(tests[site], site) for site in EXTERNAL_SITES}
    return train_out, tests_out, pd.DataFrame(audit)


def metric(obs: pd.Series, pred: pd.Series) -> dict:
    return core.metric(obs, pred)


def path_metric_table(
    cro6: pd.DataFrame, external: pd.DataFrame, analysis: str
) -> pd.DataFrame:
    models = [
        ("parameterized_PMOST", "H_PMOST_iterative"),
        ("residual_path", "H_residual_unweighted"),
        ("direct_path", "H_direct_unweighted"),
        ("fixed_fusion_0.35_0.65", "H_fusion_unweighted"),
    ]
    rows = []
    for dataset, frame, sites in [
        ("CRO-6", cro6, SITES),
        ("ICOS-external", external, EXTERNAL_SITES),
    ]:
        site_rows = []
        for site in sites:
            group = frame.loc[frame["site_id"].eq(site)]
            for model, column in models:
                row = {
                    "analysis": analysis,
                    "dataset": dataset,
                    "scope": "site",
                    "site_id": site,
                    "model": model,
                    **metric(group["H_F_MDS"], group[column]),
                }
                rows.append(row)
                site_rows.append(row)
        site_table = pd.DataFrame(site_rows)
        for model, _ in models:
            selected = site_table.loc[site_table["model"].eq(model)]
            rows.append(
                {
                    "analysis": analysis,
                    "dataset": dataset,
                    "scope": "site_macro",
                    "site_id": "site_mean",
                    "model": model,
                    "n": int(selected["n"].sum()),
                    "R2": float(selected["R2"].mean()),
                    "RMSE": float(selected["RMSE"].mean()),
                    "MAE": float(selected["MAE"].mean()),
                    "Bias": float(selected["Bias"].mean()),
                }
            )
        for model, column in models:
            rows.append(
                {
                    "analysis": analysis,
                    "dataset": dataset,
                    "scope": "pooled",
                    "site_id": "pooled",
                    "model": model,
                    **metric(frame["H_F_MDS"], frame[column]),
                }
            )
    return pd.DataFrame(rows)


def fit_h_predictions(
    train: pd.DataFrame,
    tests: dict[str, pd.DataFrame],
    features: list[str],
    label: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print(f"{label}: FIT CRO-6 LOSO H MODELS", flush=True)
    oof, audit = fixed.fit_unweighted_loso(train, features)
    print(f"{label}: FIT FINAL CRO-6 H MODELS FOR EXTERNAL SITES", flush=True)
    external = core.add_external_h_predictions(train, tests, features)
    metrics = path_metric_table(oof, external, label)
    return oof, external, metrics, pd.DataFrame(audit)


def mead_group_leaveout(
    train: pd.DataFrame, features: list[str], label: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = train.loc[~train["site_id"].isin(MEAD_SITES)].copy()
    te = train.loc[train["site_id"].isin(MEAD_SITES)].copy()
    weights = np.ones(len(tr), dtype=float)
    residual = moe.fit_pred_weighted(
        tr, te, features, "residual_iterative", True, weights, 20265301
    )
    direct = moe.fit_pred_weighted(
        tr, te, features, "H_F_MDS", False, weights, 20265311
    )
    out = te[
        ["site_id", "TIMESTAMP_START", "H_F_MDS", "H_PMOST_iterative"]
    ].copy()
    out["H_residual_unweighted"] = residual
    out["H_direct_unweighted"] = direct
    out["H_fusion_unweighted"] = 0.35 * residual + 0.65 * direct
    rows = []
    for site, group in out.groupby("site_id", sort=False):
        for model, column in [
            ("parameterized_PMOST", "H_PMOST_iterative"),
            ("residual_path", "H_residual_unweighted"),
            ("direct_path", "H_direct_unweighted"),
            ("fixed_fusion_0.35_0.65", "H_fusion_unweighted"),
        ]:
            rows.append(
                {
                    "analysis": label,
                    "scope": "site",
                    "site_id": site,
                    "model": model,
                    **metric(group["H_F_MDS"], group[column]),
                }
            )
    site = pd.DataFrame(rows)
    for model in site["model"].unique():
        group = site.loc[site["model"].eq(model)]
        rows.append(
            {
                "analysis": label,
                "scope": "site_macro",
                "site_id": "Mead_site_mean",
                "model": model,
                "n": int(group["n"].sum()),
                "R2": float(group["R2"].mean()),
                "RMSE": float(group["RMSE"].mean()),
                "MAE": float(group["MAE"].mean()),
                "Bias": float(group["Bias"].mean()),
            }
        )
    return out, pd.DataFrame(rows)


def risk_deciles(frame: pd.DataFrame, dataset: str) -> tuple[pd.DataFrame, dict]:
    work = frame[
        ["site_id", "cro6_percentile_ensemble_risk_score", "H_F_MDS",
         "H_fusion_unweighted"]
    ].copy()
    work["absolute_error"] = (
        work["H_fusion_unweighted"] - work["H_F_MDS"]
    ).abs()
    work["risk_group"] = (
        pd.qcut(
            work["cro6_percentile_ensemble_risk_score"],
            q=10,
            labels=False,
            duplicates="drop",
        )
        .astype(int)
        + 1
    )
    summary = (
        work.groupby("risk_group", observed=True)
        .agg(
            n=("absolute_error", "size"),
            mean_risk_score=("cro6_percentile_ensemble_risk_score", "mean"),
            mean_absolute_error=("absolute_error", "mean"),
            median_absolute_error=("absolute_error", "median"),
            sd_absolute_error=("absolute_error", "std"),
        )
        .reset_index()
    )
    summary["se"] = summary["sd_absolute_error"] / np.sqrt(summary["n"])
    summary["ci95_low"] = summary["mean_absolute_error"] - 1.96 * summary["se"]
    summary["ci95_high"] = summary["mean_absolute_error"] + 1.96 * summary["se"]
    summary.insert(0, "dataset", dataset)
    rho = work["cro6_percentile_ensemble_risk_score"].rank(method="average").corr(
        work["absolute_error"].rank(method="average")
    )
    first = float(summary.iloc[0]["mean_absolute_error"])
    last = float(summary.iloc[-1]["mean_absolute_error"])
    diagnostic = {
        "dataset": dataset,
        "n": int(len(work)),
        "spearman_rho": float(rho),
        "lowest_group_MAE": first,
        "highest_group_MAE": last,
        "highest_to_lowest_MAE_ratio": last / first,
        "monotonic_non_decreasing_group_MAE": bool(
            np.all(np.diff(summary["mean_absolute_error"].to_numpy(float)) >= 0)
        ),
    }
    return summary, diagnostic


def run_strict_reliability(
    train: pd.DataFrame,
    cro6: pd.DataFrame,
    external: pd.DataFrame,
    features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    edges = core.flux_edges(cro6["H_fusion_unweighted"])
    cro6 = cro6.copy()
    cro6["cro6_fixed_flux_regime_bin"] = core.flux_bins(
        cro6["H_fusion_unweighted"], edges
    )

    print("QC0 MAIN: FIT STRICT TWO-LEVEL H ERROR TARGETS", flush=True)
    nested_error_frames, nested_h_audit = core.build_strict_nested_h_error_frames(
        train, cro6, features
    )
    print("QC0 MAIN: FIT STRICT CRO-6 RISK SCORES", flush=True)
    score, shap, cro6_audit = core.crossfit_cro6_percentile_score(
        cro6, nested_error_frames, edges
    )
    cro6["cro6_percentile_ensemble_risk_score"] = score

    external = external.copy()
    external["cro6_fixed_flux_regime_bin"] = core.flux_bins(
        external["H_fusion_unweighted"], edges
    )
    print("QC0 MAIN: FIT EXTERNAL DEPLOYMENT RISK SCORES", flush=True)
    ext_score, raw_mean, components, ext_audit = core.deployment_percentile_score(
        cro6, external, edges
    )
    external["cro6_raw_risk_score_six_model_mean_diagnostic"] = raw_mean
    external["cro6_percentile_ensemble_risk_score"] = ext_score
    for site, values in components.items():
        external[f"percentile_component_calibrated_{site.replace('-', '_')}"] = values

    thresholds, threshold_rows = core.thresholds_for_workpoints(cro6)
    cro6 = core.apply_workpoints(cro6, thresholds)
    external = core.apply_workpoints(external, thresholds)
    site_metrics, macro_metrics = core.summarize_workpoints(cro6, external)
    q85_external = core.q85_metric_table(external)

    np.save(OUT_DIR / "cro6_qc0_strict_raw_risk_shap.npy", shap)
    (OUT_DIR / "cro6_qc0_strict_raw_risk_shap_features.json").write_text(
        json.dumps(matched.RISK_FEATURES, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    pd.DataFrame(threshold_rows).to_csv(
        OUT_DIR / "qc0_workpoint_thresholds.csv", index=False
    )
    site_metrics.to_csv(OUT_DIR / "qc0_workpoint_site_metrics.csv", index=False)
    macro_metrics.to_csv(OUT_DIR / "qc0_workpoint_macro_metrics.csv", index=False)
    q85_external.to_csv(OUT_DIR / "qc0_external_q85_metrics.csv", index=False)

    manifest = {
        "fixed_edges": [None if not np.isfinite(x) else float(x) for x in edges],
        "thresholds": {
            str(q): {str(k): float(v) for k, v in values.items()}
            for q, values in thresholds.items()
        },
        "strict_nested_H_error_audit": nested_h_audit,
        "cro6_crossfit_audit": cro6_audit,
        "external_deployment_audit": ext_audit,
    }
    return cro6, external, manifest


def compact_predictions(
    frame: pd.DataFrame, external: bool = False
) -> pd.DataFrame:
    columns = [
        "site_id",
        "timestamp" if external else "TIMESTAMP_START",
        "H_F_MDS",
        "H_F_MDS_QC",
        "H_PMOST_iterative",
        "H_residual_unweighted",
        "H_direct_unweighted",
        "H_fusion_unweighted",
        "cro6_fixed_flux_regime_bin",
        "cro6_percentile_ensemble_risk_score",
    ]
    for q in core.WORKPOINTS:
        suffix = int(round(q * 100))
        columns += [
            f"cro6_percentile_risk_threshold_q{suffix}",
            f"cro6_percentile_reliability_flag_q{suffix}",
        ]
    if external:
        columns += [
            "cro6_raw_risk_score_six_model_mean_diagnostic",
            *[
                f"percentile_component_calibrated_{site.replace('-', '_')}"
                for site in SITES
            ],
        ]
    return frame[[c for c in columns if c in frame]].copy()


def package_versions() -> dict:
    packages = ["lightgbm", "numpy", "pandas", "scikit-learn", "scipy"]
    values = {}
    for package in packages:
        try:
            values[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            values[package] = None
    return values


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("LOAD 128-FEATURE CRO-6 AND ICOS TABLES", flush=True)
    train, tests, features, highres_fill_audit, highres_cols = (
        moe.fast.full.prepare_data_with_highres()
    )
    features = list(dict.fromkeys(features))
    train = attach_cro6_qc(train)
    tests = attach_external_qc(tests)

    external_full = pd.concat(
        [tests[site].assign(site_id=site) for site in EXTERNAL_SITES],
        ignore_index=True,
    )
    qc_audit = pd.concat(
        [
            qc_distribution(train, "CRO-6"),
            qc_distribution(external_full, "ICOS-external"),
        ],
        ignore_index=True,
    )
    qc_audit.to_csv(OUT_DIR / "reference_and_input_qc_distribution.csv", index=False)
    highres_fill_audit.to_csv(OUT_DIR / "highres_feature_fill_audit.csv", index=False)

    # Primary measured-H analysis.
    train_qc0, tests_qc0, filter_qc0 = filter_target_qc(train, tests, {0})
    filter_qc0.to_csv(OUT_DIR / "qc0_sample_filter_audit.csv", index=False)
    qc0_oof_checkpoint = OUT_DIR / "_checkpoint_qc0_oof.pkl"
    qc0_external_checkpoint = OUT_DIR / "_checkpoint_qc0_external.pkl"
    qc0_metrics_checkpoint = OUT_DIR / "_checkpoint_qc0_metrics.csv"
    qc0_audit_checkpoint = OUT_DIR / "_checkpoint_qc0_loso_audit.csv"
    if all(
        path.exists()
        for path in [
            qc0_oof_checkpoint,
            qc0_external_checkpoint,
            qc0_metrics_checkpoint,
            qc0_audit_checkpoint,
        ]
    ):
        print("QC0 MAIN: LOAD H-MODEL CHECKPOINTS", flush=True)
        oof_qc0 = pd.read_pickle(qc0_oof_checkpoint)
        ext_qc0 = pd.read_pickle(qc0_external_checkpoint)
        metrics_qc0 = pd.read_csv(qc0_metrics_checkpoint)
        h_audit_qc0 = pd.read_csv(qc0_audit_checkpoint)
    else:
        oof_qc0, ext_qc0, metrics_qc0, h_audit_qc0 = fit_h_predictions(
            train_qc0, tests_qc0, features, "H_QC0_primary"
        )
        oof_qc0.to_pickle(qc0_oof_checkpoint)
        ext_qc0.to_pickle(qc0_external_checkpoint)
        metrics_qc0.to_csv(qc0_metrics_checkpoint, index=False)
        h_audit_qc0.to_csv(qc0_audit_checkpoint, index=False)
    mead_pred_qc0, mead_metrics_qc0 = mead_group_leaveout(
        train_qc0, features, "H_QC0_primary"
    )

    # Strict reliability must use only measured-H targets.
    cro6_risk = oof_qc0.copy()
    cro6_risk["TIMESTAMP_START"] = core.normalize_timestamp_start(
        cro6_risk["TIMESTAMP_START"]
    )
    external_risk = ext_qc0.copy()
    cro6_risk, external_risk, risk_manifest = run_strict_reliability(
        train_qc0, cro6_risk, external_risk, features
    )
    compact_predictions(cro6_risk).to_csv(
        OUT_DIR / "cro6_qc0_strict_predictions.csv", index=False
    )
    compact_predictions(external_risk, external=True).to_csv(
        OUT_DIR / "external_qc0_strict_predictions.csv", index=False
    )

    # Random-retention controls at identical site-by-flux-bin counts.
    internal_random = downstream.random_retention_control(
        cro6_risk, repeats=RANDOM_REPEATS
    )
    external_random, external_random_summary = (
        downstream.external_random_retention_control(
            external_risk, repeats=RANDOM_REPEATS
        )
    )
    internal_random.to_csv(
        OUT_DIR / "qc0_cro6_random_retention_500.csv", index=False
    )
    external_random.to_csv(
        OUT_DIR / "qc0_external_random_retention_500_by_site.csv", index=False
    )
    external_random_summary.to_csv(
        OUT_DIR / "qc0_external_random_retention_summary.csv", index=False
    )

    risk_tables = []
    risk_diagnostics = []
    for label, frame in [
        ("CRO-6", cro6_risk),
        ("ICOS-external", external_risk),
    ]:
        table, diagnostic = risk_deciles(frame, label)
        risk_tables.append(table)
        risk_diagnostics.append(diagnostic)
    pd.concat(risk_tables, ignore_index=True).to_csv(
        OUT_DIR / "qc0_risk_score_decile_validation.csv", index=False
    )
    pd.DataFrame(risk_diagnostics).to_csv(
        OUT_DIR / "qc0_risk_score_diagnostics.csv", index=False
    )

    # Target-QC sensitivity: measured plus good-quality MDS fills.
    train_qc01, tests_qc01, filter_qc01 = filter_target_qc(train, tests, {0, 1})
    filter_qc01.to_csv(OUT_DIR / "qc01_sample_filter_audit.csv", index=False)
    oof_qc01, ext_qc01, metrics_qc01, h_audit_qc01 = fit_h_predictions(
        train_qc01, tests_qc01, features, "H_QC0_or_1_sensitivity"
    )
    mead_pred_qc01, mead_metrics_qc01 = mead_group_leaveout(
        train_qc01, features, "H_QC0_or_1_sensitivity"
    )

    # Input-QC sensitivity: measured H and high-quality G, TA, SW_IN inputs.
    train_input, tests_input, filter_input = filter_target_qc(
        train, tests, {0}, require_input_qc=True
    )
    filter_input.to_csv(OUT_DIR / "qc0_core_input_qc_sample_filter_audit.csv", index=False)
    oof_input, ext_input, metrics_input, h_audit_input = fit_h_predictions(
        train_input, tests_input, features, "H_QC0_core_input_QC0_or_1_sensitivity"
    )
    mead_pred_input, mead_metrics_input = mead_group_leaveout(
        train_input, features, "H_QC0_core_input_QC0_or_1_sensitivity"
    )

    all_metrics = pd.concat(
        [metrics_qc0, metrics_qc01, metrics_input], ignore_index=True
    )
    all_metrics.to_csv(OUT_DIR / "h_path_ablation_and_sensitivity_metrics.csv", index=False)
    pd.concat(
        [mead_metrics_qc0, mead_metrics_qc01, mead_metrics_input],
        ignore_index=True,
    ).to_csv(OUT_DIR / "mead_group_leaveout_sensitivity_metrics.csv", index=False)
    mead_pred_qc0.to_csv(OUT_DIR / "mead_qc0_group_leaveout_predictions.csv", index=False)

    pd.concat(
        [
            pd.DataFrame(h_audit_qc0).assign(analysis="H_QC0_primary"),
            pd.DataFrame(h_audit_qc01).assign(analysis="H_QC0_or_1_sensitivity"),
            pd.DataFrame(h_audit_input).assign(
                analysis="H_QC0_core_input_QC0_or_1_sensitivity"
            ),
        ],
        ignore_index=True,
    ).to_csv(OUT_DIR / "loso_training_audit.csv", index=False)

    # Do not reinterpret partial QC0 records as complete daily ET observations.
    eta_boundary = {
        "primary_manuscript_decision": (
            "Do not use measured-H-only records to claim complete daily ETa validation. "
            "The existing ETa calculation is retained only as an energy-balance-derived "
            "error-propagation analysis and must not be described as validation against "
            "independently observed actual evapotranspiration."
        ),
        "reason": (
            "H_F_MDS_QC=0 filters individual half-hour/hour records; summing only those "
            "records does not reconstruct a complete day."
        ),
    }
    (OUT_DIR / "eta_interpretation_boundary.json").write_text(
        json.dumps(eta_boundary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    manifest = {
        "experiment": "PMOST-RADS measured-H strict reanalysis",
        "primary_reference_rule": "H_F_MDS_QC == 0",
        "primary_reference_interpretation": "EC-measured H records only",
        "sensitivity_reference_rule": "H_F_MDS_QC in {0, 1}",
        "input_qc_sensitivity_rule": (
            "H_F_MDS_QC == 0 and G_F_MDS_QC, TA_F_MDS_QC, SW_IN_F_QC in {0, 1}"
        ),
        "H_model": "unweighted dual-path LightGBM, fusion 0.35/0.65",
        "H_model_parameters": corrected_model_params(20261001),
        "risk_model_parameters": corrected_risk_params(20264001),
        "row_subsampling_note": (
            "subsample_freq=1 was added so the documented subsample=0.85 is effective"
        ),
        "random_retention_repeats": RANDOM_REPEATS,
        "random_retention_seed_internal": 20260711,
        "random_retention_seed_external": 20260722,
        "strict_two_level_site_exclusion": True,
        "external_H_used_for_training_or_rule_fitting": False,
        "n_H_features": len(features),
        "H_features": features,
        "high_resolution_feature_columns": highres_cols,
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            **package_versions(),
        },
        "risk_analysis": risk_manifest,
        "eta_interpretation_boundary": eta_boundary,
    }
    (OUT_DIR / "measured_h_reanalysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    primary = all_metrics.loc[
        (all_metrics["analysis"].eq("H_QC0_primary"))
        & (all_metrics["scope"].eq("site_macro"))
    ]
    print("PRIMARY QC0 H METRICS", flush=True)
    print(primary.to_string(index=False), flush=True)
    print("QC0 RELIABILITY MACRO", flush=True)
    print(
        pd.read_csv(OUT_DIR / "qc0_workpoint_macro_metrics.csv").to_string(index=False),
        flush=True,
    )
    print("QC0 RISK DIAGNOSTICS", flush=True)
    print(pd.DataFrame(risk_diagnostics).to_string(index=False), flush=True)
    print("WROTE", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
