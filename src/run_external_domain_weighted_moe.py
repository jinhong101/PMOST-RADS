from __future__ import annotations
from package_paths import data_root, output_root

import argparse
import importlib.util
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def find_data_dir() -> Path:
    return data_root()

DATA_DIR = data_root()
AGENT_DIR = Path(__file__).resolve().parent
OUT_DIR = output_root() / "129_external_domain_weighted_moe"
FAST_SCRIPT = AGENT_DIR / "run_external_highres_state_augmented_fast_screen.py"

STRATEGIES = {
    "all_cro6": None,
    "europe_only": ["DE-Geb", "DE-Kli"],
    "no_mead": ["DE-Geb", "DE-Kli", "US-CRT"],
}

STATE_COLS = [
    "SW_IN_F",
    "available_energy",
    "USTAR",
    "TA_F_MDS",
    "VPD_F_MDS",
    "T_rad_minus_TA",
    "H_PMOST_iterative",
    "HEIGHTC_m",
]


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


fast = import_module(FAST_SCRIPT, "highres_fast")


def metrics(obs, pred) -> dict:
    return fast.metrics(obs, pred)


def model_params(seed: int) -> dict:
    return dict(
        objective="regression",
        n_estimators=240,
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


def gate_params(seed: int) -> dict:
    p = model_params(seed)
    p.update(n_estimators=160, min_child_samples=200, num_leaves=16, reg_lambda=20.0)
    return p


def numeric_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def usable_cols(train: pd.DataFrame, test: pd.DataFrame, candidates: list[str], max_missing: float = 0.98) -> list[str]:
    out = []
    for c in candidates:
        if c not in train.columns or c not in test.columns:
            continue
        tr = pd.to_numeric(train[c], errors="coerce")
        te = pd.to_numeric(test[c], errors="coerce")
        if tr.notna().mean() >= 1 - max_missing and te.notna().mean() >= 1 - max_missing:
            out.append(c)
    return out


def state_similarity_weights(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], gamma: float = 1.6) -> np.ndarray:
    if not cols:
        return np.ones(len(train))
    tr = numeric_frame(train, cols)
    te = numeric_frame(test, cols)
    center = te.median(axis=0)
    scale = pd.concat([tr, te], axis=0).std(axis=0).replace(0, np.nan)
    z = ((tr - center) / scale).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    dist = np.sqrt(np.nanmean(np.square(z.to_numpy(float)), axis=1))
    w = np.exp(-gamma * dist)
    w = np.clip(w, 0.20, 5.0)
    return w / np.nanmean(w)


def domain_classifier_weights(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> np.ndarray:
    if not cols:
        return np.ones(len(train))
    tr = numeric_frame(train, cols)
    te = numeric_frame(test, cols)
    med = pd.concat([tr, te], axis=0).median(axis=0)
    tr = tr.fillna(med)
    te = te.fillna(med)
    n_target = min(len(te), 60000)
    te_sample = te.sample(n=n_target, random_state=20260901) if len(te) > n_target else te
    n_source = min(len(tr), max(20000, n_target))
    tr_sample = tr.sample(n=n_source, random_state=20260902) if len(tr) > n_source else tr
    x = pd.concat([tr_sample, te_sample], axis=0).to_numpy(float)
    y = np.r_[np.zeros(len(tr_sample)), np.ones(len(te_sample))]
    scaler = StandardScaler()
    xs = scaler.fit_transform(x)
    clf = LogisticRegression(max_iter=500, class_weight="balanced", C=0.5, solver="lbfgs")
    clf.fit(xs, y)
    p = clf.predict_proba(scaler.transform(tr.to_numpy(float)))[:, 1]
    odds = p / np.clip(1.0 - p, 1e-4, None)
    w = np.clip(odds, 0.20, 5.0)
    return w / np.nanmean(w)


def fit_pred_weighted(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    target: str,
    add_base: bool,
    sample_weight: np.ndarray,
    seed: int,
) -> np.ndarray:
    model = lgb.LGBMRegressor(**model_params(seed))
    model.fit(train[features], train[target], sample_weight=sample_weight)
    pred = model.predict(test[features])
    if add_base:
        pred = test["H_PMOST_iterative"].to_numpy(float) + pred
    return pred


def oof_source_predictions(train: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    parts = []
    sites = sorted(train["site_id"].unique())
    for i, site in enumerate(sites):
        tr = train.loc[train["site_id"].ne(site)].copy()
        te = train.loc[train["site_id"].eq(site)].copy()
        if len(tr) < 1000 or len(te) == 0:
            continue
        w = np.ones(len(tr))
        pred_res = fit_pred_weighted(tr, te, features, "residual_iterative", True, w, 20260910 + i)
        pred_dir = fit_pred_weighted(tr, te, features, "H_F_MDS", False, w, 20260930 + i)
        oof_cols = ["site_id", "H_F_MDS", "H_PMOST_iterative"] + [
            c for c in features if c not in {"site_id", "H_F_MDS", "H_PMOST_iterative"}
        ]
        out = te[list(dict.fromkeys(oof_cols))].copy()
        out["pred_res_oof"] = pred_res
        out["pred_dir_oof"] = pred_dir
        parts.append(out)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def train_gate(train: pd.DataFrame, features: list[str], gate_features: list[str]):
    oof = oof_source_predictions(train, features)
    if oof.empty:
        return None, gate_features
    denom = oof["pred_res_oof"].to_numpy(float) - oof["pred_dir_oof"].to_numpy(float)
    alpha = np.where(np.abs(denom) > 1e-6, (oof["H_F_MDS"].to_numpy(float) - oof["pred_dir_oof"].to_numpy(float)) / denom, 0.35)
    alpha = np.clip(alpha, 0.0, 1.0)
    cols = list(dict.fromkeys([c for c in gate_features if c in oof.columns]))
    model = lgb.LGBMRegressor(**gate_params(20260951))
    model.fit(oof[cols], alpha)
    return model, cols


def run_one(
    station: str,
    strategy: str,
    sites,
    train_all: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    use_gate: bool = True,
):
    train = train_all if sites is None else train_all.loc[train_all["site_id"].isin(sites)].copy()
    state_cols = usable_cols(train, test, STATE_COLS, max_missing=0.50)
    domain_candidates = [c for c in features if c.startswith(("hr_", "met_"))] + state_cols
    domain_cols = usable_cols(train, test, list(dict.fromkeys(domain_candidates)), max_missing=0.95)

    w_state = state_similarity_weights(train, test, state_cols, gamma=1.6)
    w_domain = domain_classifier_weights(train, test, domain_cols)
    weight_sets = {
        "uniform": np.ones(len(train)),
        "state_weighted": w_state,
        "domain_weighted": w_domain,
        "state_x_domain": np.clip(w_state * w_domain, 0.15, 6.0),
    }
    for key in list(weight_sets):
        weight_sets[key] = weight_sets[key] / np.nanmean(weight_sets[key])

    gate_features = list(dict.fromkeys(state_cols + domain_cols))
    gate, gate_cols = train_gate(train, features, gate_features) if use_gate else (None, [])

    rows = [
        {
            "station": station,
            "strategy": strategy,
            "weighting": "none",
            "model": "PMOST baseline",
            "source_sites": ",".join(sorted(train["site_id"].unique())),
            "n_features": len(features),
            "n_domain_cols": len(domain_cols),
            **metrics(test["H_F_MDS"], test["H_PMOST_iterative"]),
        }
    ]
    preds = test[["timestamp", "H_F_MDS", "H_PMOST_iterative"]].copy()
    preds["station"] = station
    preds["strategy"] = strategy
    preds["source_sites"] = ",".join(sorted(train["site_id"].unique()))

    for label, weights in weight_sets.items():
        pred_res = fit_pred_weighted(train, test, features, "residual_iterative", True, weights, seed=20261001)
        pred_dir = fit_pred_weighted(train, test, features, "H_F_MDS", False, weights, seed=20261011)
        pred_fixed = 0.35 * pred_res + 0.65 * pred_dir
        rows.extend(
            [
                {"station": station, "strategy": strategy, "weighting": label, "model": "Residual path", "source_sites": preds["source_sites"].iloc[0], "n_features": len(features), "n_domain_cols": len(domain_cols), **metrics(test["H_F_MDS"], pred_res)},
                {"station": station, "strategy": strategy, "weighting": label, "model": "Direct path", "source_sites": preds["source_sites"].iloc[0], "n_features": len(features), "n_domain_cols": len(domain_cols), **metrics(test["H_F_MDS"], pred_dir)},
                {"station": station, "strategy": strategy, "weighting": label, "model": "Fixed fusion 0.35", "source_sites": preds["source_sites"].iloc[0], "n_features": len(features), "n_domain_cols": len(domain_cols), **metrics(test["H_F_MDS"], pred_fixed)},
            ]
        )
        preds[f"H_residual_{label}"] = pred_res
        preds[f"H_direct_{label}"] = pred_dir
        preds[f"H_fusion_fixed_{label}"] = pred_fixed
        if gate is not None and gate_cols:
            alpha = np.clip(gate.predict(test[gate_cols]), 0.05, 0.95)
            pred_moe = alpha * pred_res + (1.0 - alpha) * pred_dir
            rows.append(
                {
                    "station": station,
                    "strategy": strategy,
                    "weighting": label,
                    "model": "Dynamic MOE gate",
                    "source_sites": preds["source_sites"].iloc[0],
                    "n_features": len(features),
                    "n_domain_cols": len(domain_cols),
                    **metrics(test["H_F_MDS"], pred_moe),
                }
            )
            preds[f"H_moe_{label}"] = pred_moe
            preds[f"alpha_moe_{label}"] = alpha

    weight_audit = pd.DataFrame(
        [
            {
                "station": station,
                "strategy": strategy,
                "weighting": label,
                "min": float(np.min(w)),
                "median": float(np.median(w)),
                "max": float(np.max(w)),
                "state_cols": ",".join(state_cols),
                "domain_cols": ",".join(domain_cols),
                "gate_cols": ",".join(gate_cols),
            }
            for label, w in weight_sets.items()
        ]
    )
    return pd.DataFrame(rows), preds, weight_audit


def main() -> None:
    parser = argparse.ArgumentParser(description="External domain-weighted mixture-of-experts validation.")
    parser.add_argument("--station", action="append", default=None)
    parser.add_argument("--strategy", action="append", default=None)
    parser.add_argument("--no-gate", action="store_true", help="Skip dynamic MOE gate to run faster.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, tests, features, highres_audit, hr_cols = fast.full.prepare_data_with_highres()
    features = list(dict.fromkeys(features))
    station_filter = set(args.station or tests.keys())
    strategy_filter = set(args.strategy or STRATEGIES.keys())
    highres_audit.to_csv(OUT_DIR / "input_highres_fill_audit.csv", index=False)
    (OUT_DIR / "input_feature_columns.txt").write_text("\n".join(features), encoding="utf-8")
    (OUT_DIR / "input_highres_columns.txt").write_text("\n".join(hr_cols), encoding="utf-8")

    metric_parts = []
    pred_parts = []
    audit_parts = []
    for station, test in tests.items():
        if station not in station_filter:
            continue
        for strategy, sites in STRATEGIES.items():
            if strategy not in strategy_filter:
                continue
            print("RUN", station, strategy, "n_train", len(train if sites is None else train.loc[train["site_id"].isin(sites)]), "n_test", len(test), flush=True)
            rows, preds, audit = run_one(station, strategy, sites, train, test, features, use_gate=not args.no_gate)
            metric_parts.append(rows)
            pred_parts.append(preds)
            audit_parts.append(audit)
            print(rows.sort_values("R2", ascending=False).head(8).to_string(index=False), flush=True)
            pd.concat(metric_parts, ignore_index=True).to_csv(OUT_DIR / "external_domain_weighted_moe_metrics_partial.csv", index=False)
            pd.concat(audit_parts, ignore_index=True).to_csv(OUT_DIR / "external_domain_weighted_moe_weight_audit_partial.csv", index=False)

    metrics_df = pd.concat(metric_parts, ignore_index=True)
    preds_df = pd.concat(pred_parts, ignore_index=True)
    audit_df = pd.concat(audit_parts, ignore_index=True)
    metrics_df.to_csv(OUT_DIR / "external_domain_weighted_moe_metrics.csv", index=False)
    preds_df.to_csv(OUT_DIR / "external_domain_weighted_moe_predictions.csv", index=False)
    audit_df.to_csv(OUT_DIR / "external_domain_weighted_moe_weight_audit.csv", index=False)
    top = metrics_df.sort_values(["station", "R2"], ascending=[True, False]).groupby("station").head(12)
    top.to_csv(OUT_DIR / "external_domain_weighted_moe_top_by_station.csv", index=False)
    print("ALL DONE")
    print(top.to_string(index=False))
    print("out_dir", OUT_DIR)


if __name__ == "__main__":
    main()
