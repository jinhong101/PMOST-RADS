from __future__ import annotations
from package_paths import data_root, output_root

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def find_data_dir() -> Path:
    return data_root()

DATA_DIR = data_root()
CRO_DIR = DATA_DIR / "23_cro6_zero_ec_dataset"
ICOS_DIR = DATA_DIR / "ICOS" / "DE-RuS" / "ICOSETC_DE-RuS_ARCHIVE_L2"
OUT_DIR = output_root() / "103_icos_de_rus_external_validation"
SIM_FILE = DATA_DIR / "00_agent" / "run_cro6_similarity_weighted_multi_regime_strong.py"

FLUXNET_FILE = ICOS_DIR / "ICOSETC_DE-RuS_FLUXNET_HH_L2.csv"
ANC_FILE = ICOS_DIR / "ICOSETC_DE-RuS_ANCILLARY_L2.csv"
INST_FILE = ICOS_DIR / "ICOSETC_DE-RuS_INST_L2.csv"
CONFIG_FILE = CRO_DIR / "loso_residual_model_config_cro6_core_v2.json"
TRAIN_FILE = CRO_DIR / "pmost_predictions_cro6_v2_features.csv"

KAPPA = 0.4
CP = 1004.67
RD = 287.05
SIGMA = 5.670374419e-8
GRAVITY = 9.80665
EPSILON = 0.98
KB_INV = 7.0


def load_simstrong():
    spec = importlib.util.spec_from_file_location("simstrong", SIM_FILE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def heightc_from_ancillary() -> float:
    anc = pd.read_csv(ANC_FILE)
    rows = anc[anc["VARIABLE"].astype(str).str.upper().eq("HEIGHTC")].copy()
    rows["DATAVALUE"] = pd.to_numeric(rows["DATAVALUE"], errors="coerce")
    vals = rows.loc[rows["DATAVALUE"] > 0, "DATAVALUE"].dropna()
    if len(vals) == 0:
        raise ValueError("No positive HEIGHTC in ancillary file")
    return float(vals.median())


def observation_height_from_inst(default: float = 2.63) -> tuple[float, dict]:
    audit = {"z_source": "default", "z_m": default}
    if not INST_FILE.exists():
        return default, audit
    inst = pd.read_csv(INST_FILE)
    if "INSTOM_HEIGHT" in inst.columns:
        h = pd.to_numeric(inst["INSTOM_HEIGHT"], errors="coerce")
    elif {"VARIABLE", "DATAVALUE"}.issubset(inst.columns):
        h = pd.to_numeric(
            inst.loc[inst["VARIABLE"].astype(str).eq("INSTOM_HEIGHT"), "DATAVALUE"],
            errors="coerce",
        )
    else:
        return default, audit
    vals = h[(h >= 2.0) & (h <= 3.5)].dropna()
    if len(vals) == 0:
        return default, audit
    z = float(vals.median())
    audit = {"z_source": "INSTOM_HEIGHT median 2.0-3.5 m", "z_m": z, "n": int(len(vals))}
    return z, audit


def psi_m(zeta):
    zeta = np.asarray(zeta, dtype=float)
    out = np.empty_like(zeta, dtype=float)
    unstable = zeta < 0
    x = np.power(np.maximum(1 - 16 * zeta[unstable], 1e-6), 0.25)
    out[unstable] = (
        2 * np.log((1 + x) / 2)
        + np.log((1 + x * x) / 2)
        - 2 * np.arctan(x)
        + np.pi / 2
    )
    out[~unstable] = -5 * zeta[~unstable]
    return out


def psi_h(zeta):
    zeta = np.asarray(zeta, dtype=float)
    out = np.empty_like(zeta, dtype=float)
    unstable = zeta < 0
    x = np.power(np.maximum(1 - 16 * zeta[unstable], 1e-6), 0.25)
    out[unstable] = 2 * np.log((1 + x * x) / 2)
    out[~unstable] = -5 * zeta[~unstable]
    return out


def build_pmost(df: pd.DataFrame, heightc_m: float, z_m: float) -> pd.DataFrame:
    out = df.copy()
    out["HEIGHTC_m"] = heightc_m
    out["z_H_m"] = z_m
    out["z_USTAR_m"] = z_m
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
        denom_m = np.log(zmd / z0m) - psi_m(zeta)
        denom_m = np.maximum(denom_m, 0.2)
        ustar = np.clip(KAPPA * ws / denom_m, 0.03, 5.0)
        denom_h = np.log(zmd / z0h) - psi_h(zeta)
        denom_h = np.maximum(denom_h, 0.2)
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


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["TIMESTAMP_START"].astype(str), format="%Y%m%d%H%M", errors="coerce")
    out["timestamp"] = ts
    out["hour"] = ts.dt.hour + ts.dt.minute / 60.0
    out["doy"] = ts.dt.dayofyear
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["doy_sin"] = np.sin(2 * np.pi * out["doy"] / 366)
    out["doy_cos"] = np.cos(2 * np.pi * out["doy"] / 366)
    out["site_id"] = "DE-RuS"

    eps = 1e-6
    out["pmost_available_energy_ratio"] = out["H_PMOST_iterative"] / (out["available_energy"].abs() + eps)
    out["tgrad_available_energy_ratio"] = out["T_rad_minus_TA"] / (out["available_energy"].abs() + eps)
    out["ustar_ws_ratio"] = out["USTAR"] / (out["WS"].abs() + eps)
    out["inv_rah_iterative"] = 1.0 / (out["rah_iterative"].abs() + eps)
    out["log_rah_iterative"] = np.log(out["rah_iterative"].abs() + eps)
    out["inv_abs_L"] = 1.0 / (out["L"].abs() + eps)
    out["stable_flag"] = (out["L"] > 0).astype(int)
    out["unstable_flag"] = (out["L"] < 0).astype(int)
    out["low_turbulence_flag"] = (out["USTAR"] < 0.1).astype(int)
    out["high_radiation_flag"] = (out["SW_IN_F"] > 600).astype(int)
    out["ustar_x_tgrad"] = out["USTAR"] * out["T_rad_minus_TA"]
    out["ws_x_tgrad"] = out["WS"] * out["T_rad_minus_TA"]
    out["available_energy_x_inv_rah"] = out["available_energy"] * out["inv_rah_iterative"]
    out["height_to_measurement_ratio"] = out["HEIGHTC_m"] / (out["z_H_m"] + eps)
    out["z0h_to_z_ratio"] = out["z0h_m"] / (out["z_H_m"] + eps)

    out = out.sort_values("timestamp")
    for col in ["USTAR", "WS", "SW_IN_F", "NETRAD", "available_energy", "T_rad_minus_TA"]:
        out[f"{col}_roll3_mean"] = out[col].rolling(3, min_periods=1).mean()
        out[f"{col}_roll6_mean"] = out[col].rolling(6, min_periods=1).mean()
    return out


def build_de_rus(features: list[str]) -> tuple[pd.DataFrame, dict]:
    header = pd.read_csv(FLUXNET_FILE, nrows=0).columns.tolist()
    want = [
        "TIMESTAMP_START", "TIMESTAMP_END", "H_F_MDS", "H_F_MDS_QC",
        "TA_F_MDS", "PA_F", "WS_F", "WS", "SW_IN_F", "NETRAD", "G_F_MDS",
        "LW_IN_F", "LW_OUT", "VPD_F",
    ]
    cols = [c for c in want if c in header]
    raw = pd.read_csv(FLUXNET_FILE, usecols=cols, na_values=[-9999, "-9999"])
    if "WS" not in raw.columns and "WS_F" in raw.columns:
        raw = raw.rename(columns={"WS_F": "WS"})
    elif "WS" in raw.columns and "WS_F" in raw.columns:
        raw["WS"] = raw["WS"].fillna(raw["WS_F"])
    raw = raw.rename(columns={"LW_IN_F": "LW_IN"})

    required = ["H_F_MDS", "TA_F_MDS", "PA_F", "WS", "SW_IN_F", "NETRAD", "G_F_MDS", "LW_IN", "LW_OUT"]
    audit = {
        "raw_rows": int(len(raw)),
        "date_start": str(raw["TIMESTAMP_START"].min()),
        "date_end": str(raw["TIMESTAMP_START"].max()),
        "valid_counts": {c: int(raw[c].notna().sum()) for c in required if c in raw.columns},
    }
    day = raw.loc[raw["SW_IN_F"] > 10].copy()
    audit["daytime_rows_sw_gt_10"] = int(len(day))
    day = day.dropna(subset=required)
    audit["common_complete_daytime_before_height"] = int(len(day))

    heightc = heightc_from_ancillary()
    z_m, z_audit = observation_height_from_inst()
    audit["heightc_m_median"] = heightc
    audit["observation_height"] = z_audit

    de = build_pmost(day, heightc, z_m)
    de = add_features(de)
    de = de.replace([np.inf, -np.inf], np.nan)
    audit["built_rows_before_feature_fill"] = int(len(de))
    return de, audit


def metrics(y, pred) -> dict:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    ok = np.isfinite(y) & np.isfinite(pred)
    y = y[ok]
    pred = pred[ok]
    return {
        "n": int(len(y)),
        "R2": float(r2_score(y, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "MAE": float(mean_absolute_error(y, pred)),
        "Bias": float(np.mean(pred - y)),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sim = load_simstrong()
    cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    features = cfg["features"]
    train = pd.read_csv(TRAIN_FILE)

    need_train = ["site_id", "H_F_MDS", "H_PMOST_iterative", "residual_iterative"] + features
    train = train.replace([np.inf, -np.inf], np.nan).dropna(subset=[c for c in need_train if c in train.columns]).copy()

    de, audit = build_de_rus(features)
    train_medians = train[features].median(numeric_only=True)
    missing_features = []
    for f in features:
        if f not in de.columns:
            de[f] = train_medians.get(f, 0.0)
            missing_features.append(f)
        else:
            de[f] = de[f].fillna(train_medians.get(f, de[f].median()))
    de = de.dropna(subset=["H_F_MDS", "H_PMOST_iterative"] + features).copy()
    audit["final_rows"] = int(len(de))
    audit["missing_features_filled_from_train_median"] = missing_features

    state_cols = ["SW_IN_F", "available_energy", "USTAR", "TA_F_MDS", "T_rad_minus_TA", "H_PMOST_iterative", "HEIGHTC_m"]
    weights = sim.sim_weights(train, de, state_cols, gamma=1.50, min_w=0.35, max_w=3.0)
    pred_res_path = sim.fit_pred(train, de, features, "residual_iterative", True, weights, seed=20260741)
    pred_dir_path = sim.fit_pred(train, de, features, "H_F_MDS", False, weights, seed=20260751)
    pred_fusion = 0.35 * pred_res_path + 0.65 * pred_dir_path

    de["H_residual_path"] = pred_res_path
    de["H_direct_path"] = pred_dir_path
    de["H_PMOST_RADS"] = pred_fusion
    rows = [
        {"model": "PMOST baseline", **metrics(de["H_F_MDS"], de["H_PMOST_iterative"])},
        {"model": "Residual path", **metrics(de["H_F_MDS"], de["H_residual_path"])},
        {"model": "Direct path", **metrics(de["H_F_MDS"], de["H_direct_path"])},
        {"model": "Fusion output", **metrics(de["H_F_MDS"], de["H_PMOST_RADS"])},
    ]
    metric_df = pd.DataFrame(rows)

    if "H_F_MDS_QC" in de.columns:
        qc = de.loc[de["H_F_MDS_QC"] == 0].copy()
        audit["h_qc0_rows"] = int(len(qc))
        if len(qc) > 1000:
            qc_rows = [
                {"subset": "H_F_MDS_QC0", "model": "PMOST baseline", **metrics(qc["H_F_MDS"], qc["H_PMOST_iterative"])},
                {"subset": "H_F_MDS_QC0", "model": "Fusion output", **metrics(qc["H_F_MDS"], qc["H_PMOST_RADS"])},
            ]
            pd.DataFrame(qc_rows).to_csv(OUT_DIR / "de_rus_external_validation_high_quality_metrics.csv", index=False)

    metric_df.to_csv(OUT_DIR / "de_rus_external_validation_metrics.csv", index=False)
    keep_cols = [
        "timestamp", "H_F_MDS", "H_F_MDS_QC", "H_PMOST_iterative",
        "H_residual_path", "H_direct_path", "H_PMOST_RADS", "WS", "USTAR",
        "SW_IN_F", "NETRAD", "G_F_MDS", "TA_F_MDS", "T_rad_K",
        "T_rad_minus_TA", "available_energy", "HEIGHTC_m", "z_H_m",
    ]
    de[[c for c in keep_cols if c in de.columns]].to_csv(OUT_DIR / "de_rus_external_validation_predictions.csv", index=False)
    (OUT_DIR / "de_rus_external_validation_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print(metric_df.to_string(index=False))
    print("weights", weights)
    print("audit", json.dumps(audit, ensure_ascii=False))
    print("out_dir", OUT_DIR)


if __name__ == "__main__":
    main()
