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
FR_EM2 = DATA_DIR / "ICOS" / "FR-EM2"
ARCHIVE = FR_EM2 / "ICOSETC_FR-EM2_ARCHIVE_L2"
OUT_DIR = output_root() / "105_fr_em2_archive_height_experiments"
BASE_SCRIPT = AGENT_DIR / "run_icos_de_rus_external_validation_simstrong.py"
SIM_FILE = AGENT_DIR / "run_cro6_similarity_weighted_multi_regime_strong.py"
CONFIG_FILE = CRO_DIR / "loso_residual_model_config_cro6_core_v2.json"
TRAIN_FILE = CRO_DIR / "pmost_predictions_cro6_v2_features.csv"


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


base = import_module(BASE_SCRIPT, "de_rus_base")
sim = import_module(SIM_FILE, "simstrong")

KAPPA = base.KAPPA
CP = base.CP
RD = base.RD
SIGMA = base.SIGMA
GRAVITY = base.GRAVITY
EPSILON = base.EPSILON
KB_INV = base.KB_INV


def parse_icos_date(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.replace(r"\.0$", "", regex=True).str.strip().str.slice(0, 12)
    text = text.where(text.str.len() != 8, text + "0000")
    return pd.to_datetime(text, format="%Y%m%d%H%M", errors="coerce")


def read_heightc_table() -> pd.DataFrame:
    anc = pd.read_csv(ARCHIVE / "ICOSETC_FR-EM2_ANCILLARY_L2.csv")
    wide = anc.pivot_table(index="GROUP_ID", columns="VARIABLE", values="DATAVALUE", aggfunc="first")
    rows = wide.reset_index()
    rows["HEIGHTC"] = pd.to_numeric(rows.get("HEIGHTC"), errors="coerce")
    rows["date"] = parse_icos_date(rows.get("HEIGHTC_DATE"))
    rows = rows.loc[rows["HEIGHTC"].between(0.01, 5.0) & rows["date"].notna(), ["date", "HEIGHTC"]].copy()
    rows = rows.sort_values("date")
    # Collapse repeated timestamps and smooth tiny measurement duplicates by median.
    rows = rows.groupby("date", as_index=False)["HEIGHTC"].median()
    return rows


def read_observation_height_table() -> pd.DataFrame:
    vi = pd.read_csv(ARCHIVE / "ICOSETC_FR-EM2_VARINFO_FLUXNET_HH_L2.csv")
    wide = vi.pivot_table(index="GROUP_ID", columns="VARIABLE", values="DATAVALUE", aggfunc="first")
    rows = wide.reset_index()
    rows = rows.loc[rows["VAR_INFO_VARNAME"].astype(str).isin(["WS", "WS_F", "TA_F_MDS", "TA_F"])].copy()
    rows["height"] = pd.to_numeric(rows["VAR_INFO_HEIGHT"], errors="coerce")
    rows["date"] = parse_icos_date(rows["VAR_INFO_DATE"])
    rows = rows.loc[rows["height"].between(1.5, 5.0) & rows["date"].notna(), ["date", "height"]].copy()
    rows = rows.sort_values("date").groupby("date", as_index=False)["height"].median()
    return rows


def attach_asof(ts: pd.Series, table: pd.DataFrame, value_col: str, default: float) -> pd.Series:
    left = pd.DataFrame({"timestamp": ts}).sort_values("timestamp")
    right = table.rename(columns={"date": "timestamp", value_col: "_value"}).sort_values("timestamp")
    joined = pd.merge_asof(left, right, on="timestamp", direction="backward")
    vals = joined["_value"].fillna(default)
    vals.index = left.index
    return vals.sort_index()


def build_pmost_vector(df: pd.DataFrame, heightc_m, z_m) -> pd.DataFrame:
    out = df.copy()
    out["HEIGHTC_m"] = np.asarray(heightc_m, dtype=float)
    out["z_H_m"] = np.asarray(z_m, dtype=float)
    out["z_USTAR_m"] = out["z_H_m"]
    out["epsilon"] = EPSILON
    out["kB_inv"] = KB_INV

    out["TA_K"] = out["TA_F_MDS"] + 273.15
    pa_pa = out["PA_F"] * 1000.0
    out["rho"] = pa_pa / (RD * out["TA_K"])
    lw_surface = out["LW_OUT"] - (1 - EPSILON) * out["LW_IN"]
    lw_surface = lw_surface.where(lw_surface > 1.0)
    out["T_rad_K"] = np.power(lw_surface / (EPSILON * SIGMA), 0.25)
    out["T_rad_minus_TA"] = out["T_rad_K"] - out["TA_K"]
    out["abs_T_rad_minus_TA"] = out["T_rad_minus_TA"].abs()
    out["available_energy"] = out["NETRAD"] - out["G_F_MDS"]
    out["radiation_surplus_lw"] = out["LW_OUT"] - out["LW_IN"]

    out["d_m"] = 0.67 * out["HEIGHTC_m"]
    out["z0m_m"] = np.maximum(0.123 * out["HEIGHTC_m"], 0.005)
    out["z0h_m"] = np.maximum(out["z0m_m"] / np.exp(KB_INV), 1e-5)
    out["z_minus_d_m"] = np.maximum(out["z_H_m"] - out["d_m"], out["z0m_m"] * 1.2)

    L = np.full(len(out), 1e6, dtype=float)
    H = np.zeros(len(out), dtype=float)
    ustar = np.maximum(0.03, np.minimum(out["WS"].to_numpy(float) * 0.1, 2.0))
    tgrad = out["T_rad_minus_TA"].to_numpy(float)
    rho = out["rho"].to_numpy(float)
    ta = out["TA_K"].to_numpy(float)
    zmd = out["z_minus_d_m"].to_numpy(float)
    z0m = out["z0m_m"].to_numpy(float)
    z0h = out["z0h_m"].to_numpy(float)
    ws = out["WS"].to_numpy(float)

    for _ in range(8):
        zeta = np.clip(zmd / L, -5.0, 5.0)
        denom_m = np.maximum(np.log(zmd / z0m) - base.psi_m(zeta), 0.2)
        ustar = np.clip(KAPPA * ws / denom_m, 0.03, 5.0)
        denom_h = np.maximum(np.log(zmd / z0h) - base.psi_h(zeta), 0.2)
        rah = denom_h / (KAPPA * ustar)
        H = rho * CP * tgrad / rah
        denom_l = KAPPA * GRAVITY * H
        L_new = -rho * CP * ta * np.power(ustar, 3) / denom_l
        L = np.where(np.isfinite(L_new) & (np.abs(H) > 1.0), L_new, 1e6)
        L = np.clip(L, -1e6, 1e6)

    out["USTAR"] = ustar
    out["rah_iterative"] = rah
    out["H_PMOST_iterative"] = H
    out["L"] = L
    out["residual_iterative"] = out["H_F_MDS"] - out["H_PMOST_iterative"]
    return out


def read_fr_em2_raw() -> pd.DataFrame:
    hh = ARCHIVE / "ICOSETC_FR-EM2_FLUXNET_HH_L2.csv"
    header = pd.read_csv(hh, nrows=0).columns.tolist()
    want = [
        "TIMESTAMP_START",
        "TIMESTAMP_END",
        "H_F_MDS",
        "H_F_MDS_QC",
        "TA_F_MDS",
        "PA_F",
        "WS_F",
        "WS",
        "SW_IN_F",
        "NETRAD",
        "G_F_MDS",
        "LW_IN_F",
        "LW_OUT",
        "VPD_F",
    ]
    raw = pd.read_csv(hh, usecols=[c for c in want if c in header], na_values=[-9999, "-9999"])
    if "WS" not in raw.columns and "WS_F" in raw.columns:
        raw = raw.rename(columns={"WS_F": "WS"})
    elif "WS" in raw.columns and "WS_F" in raw.columns:
        raw["WS"] = raw["WS"].fillna(raw["WS_F"])
    raw = raw.rename(columns={"LW_IN_F": "LW_IN"})
    required = ["H_F_MDS", "TA_F_MDS", "PA_F", "WS", "SW_IN_F", "NETRAD", "G_F_MDS", "LW_IN", "LW_OUT"]
    raw = raw.loc[raw["SW_IN_F"] > 10].dropna(subset=required).copy()
    raw["timestamp"] = pd.to_datetime(raw["TIMESTAMP_START"].astype(str), format="%Y%m%d%H%M", errors="coerce")
    raw = raw.loc[raw["timestamp"].notna()].sort_values("timestamp").reset_index(drop=True)
    return raw


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, features: list[str], train_medians: pd.Series) -> pd.DataFrame:
    out = test.copy()
    missing = []
    for f in features:
        if f not in out.columns:
            out[f] = train_medians.get(f, 0.0)
            missing.append(f)
        else:
            out[f] = out[f].fillna(train_medians.get(f, out[f].median()))
    out = out.dropna(subset=["H_F_MDS", "H_PMOST_iterative"] + features).copy()
    state_cols = ["SW_IN_F", "available_energy", "USTAR", "TA_F_MDS", "T_rad_minus_TA", "H_PMOST_iterative", "HEIGHTC_m"]
    weights = sim.sim_weights(train, out, state_cols, gamma=1.50, min_w=0.35, max_w=3.0)
    out["H_residual_path"] = sim.fit_pred(train, out, features, "residual_iterative", True, weights, seed=20260741)
    out["H_direct_path"] = sim.fit_pred(train, out, features, "H_F_MDS", False, weights, seed=20260751)
    out["H_PMOST_RADS"] = 0.35 * out["H_residual_path"] + 0.65 * out["H_direct_path"]
    out.attrs["weights"] = weights
    out.attrs["missing_features"] = missing
    return out


def rows_for_variant(name: str, pred: pd.DataFrame) -> list[dict]:
    rows = [
        {"variant": name, "subset": "all_daytime", "model": "PMOST baseline", **base.metrics(pred["H_F_MDS"], pred["H_PMOST_iterative"])},
        {"variant": name, "subset": "all_daytime", "model": "Residual path", **base.metrics(pred["H_F_MDS"], pred["H_residual_path"])},
        {"variant": name, "subset": "all_daytime", "model": "Direct path", **base.metrics(pred["H_F_MDS"], pred["H_direct_path"])},
        {"variant": name, "subset": "all_daytime", "model": "Fusion output", **base.metrics(pred["H_F_MDS"], pred["H_PMOST_RADS"])},
    ]
    if "H_F_MDS_QC" in pred.columns:
        qc = pred.loc[pred["H_F_MDS_QC"] == 0]
        rows.append({"variant": name, "subset": "H_F_MDS_QC0", "model": "Fusion output", **base.metrics(qc["H_F_MDS"], qc["H_PMOST_RADS"])})
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    features = cfg["features"]
    train = pd.read_csv(TRAIN_FILE)
    need_train = ["site_id", "H_F_MDS", "H_PMOST_iterative", "residual_iterative"] + features
    train = train.replace([np.inf, -np.inf], np.nan).dropna(subset=[c for c in need_train if c in train.columns]).copy()
    train_medians = train[features].median(numeric_only=True)

    raw = read_fr_em2_raw()
    hc_table = read_heightc_table()
    z_table = read_observation_height_table()
    hc_median = float(hc_table["HEIGHTC"].median())
    z_median = float(z_table["height"].median())
    print("FR-EM2 raw complete rows", len(raw), "heightc_median", hc_median, "z_median", z_median)

    variants = {}
    variants["default_0.5_2.5"] = (np.full(len(raw), 0.5), np.full(len(raw), 2.5))
    variants["archive_static_median"] = (np.full(len(raw), hc_median), np.full(len(raw), z_median))
    variants["archive_dynamic_asof"] = (
        attach_asof(raw["timestamp"], hc_table, "HEIGHTC", hc_median).to_numpy(float),
        attach_asof(raw["timestamp"], z_table, "height", z_median).to_numpy(float),
    )

    all_rows = []
    audit = {
        "raw_complete_rows": int(len(raw)),
        "heightc_records": int(len(hc_table)),
        "heightc_median": hc_median,
        "heightc_min": float(hc_table["HEIGHTC"].min()),
        "heightc_max": float(hc_table["HEIGHTC"].max()),
        "z_records": int(len(z_table)),
        "z_median": z_median,
        "z_min": float(z_table["height"].min()),
        "z_max": float(z_table["height"].max()),
    }
    keep = [
        "timestamp",
        "H_F_MDS",
        "H_F_MDS_QC",
        "H_PMOST_iterative",
        "H_residual_path",
        "H_direct_path",
        "H_PMOST_RADS",
        "HEIGHTC_m",
        "z_H_m",
        "T_rad_minus_TA",
        "available_energy",
        "SW_IN_F",
        "WS",
        "USTAR",
    ]
    for name, (hc, z) in variants.items():
        print("RUN", name, flush=True)
        built = build_pmost_vector(raw, hc, z)
        built = base.add_features(built).replace([np.inf, -np.inf], np.nan)
        built["site_id"] = "FR-EM2"
        pred = fit_predict(train, built, features, train_medians)
        all_rows.extend(rows_for_variant(name, pred))
        pred[[c for c in keep if c in pred.columns]].to_csv(OUT_DIR / f"fr_em2_{name}_predictions.csv", index=False)
        audit[name] = {
            "final_rows": int(len(pred)),
            "heightc_median_used": float(np.nanmedian(pred["HEIGHTC_m"])),
            "z_median_used": float(np.nanmedian(pred["z_H_m"])),
            "weights": {k: float(v) for k, v in pred.attrs["weights"].items()},
            "missing_features": pred.attrs["missing_features"],
        }
        print(pd.DataFrame(rows_for_variant(name, pred)).to_string(index=False), flush=True)

    metrics = pd.DataFrame(all_rows)
    metrics.to_csv(OUT_DIR / "fr_em2_archive_height_metrics.csv", index=False)
    (OUT_DIR / "fr_em2_archive_height_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ALL DONE")
    print(metrics.to_string(index=False))
    print("out_dir", OUT_DIR)


if __name__ == "__main__":
    main()
