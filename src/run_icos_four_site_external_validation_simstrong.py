from __future__ import annotations
from package_paths import data_root, output_root

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def find_data_dir() -> Path:
    return data_root()

DATA_DIR = data_root()
AGENT_DIR = Path(__file__).resolve().parent
CRO_DIR = DATA_DIR / "23_cro6_zero_ec_dataset"
ICOS_ROOT = DATA_DIR / "ICOS"
OUT_DIR = output_root() / "104_icos_four_site_external_validation"
BASE_SCRIPT = AGENT_DIR / "run_icos_de_rus_external_validation_simstrong.py"
SIM_FILE = AGENT_DIR / "run_cro6_similarity_weighted_multi_regime_strong.py"
CONFIG_FILE = CRO_DIR / "loso_residual_model_config_cro6_core_v2.json"
TRAIN_FILE = CRO_DIR / "pmost_predictions_cro6_v2_features.csv"

STATIONS = ["FR-Lam", "FR-Aur", "BE-Lon", "FR-EM2"]


def path_text(path: Path) -> str:
    return str(path).replace("\\", "/")


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


base = import_module(BASE_SCRIPT, "de_rus_base")
sim = import_module(SIM_FILE, "simstrong")


def locate_hh_file(station: str) -> Path:
    root = ICOS_ROOT / station
    hits = sorted(
        [
            p
            for p in root.rglob("*.csv")
            if "FLUXNET_FLUXMET_HH" in p.name.upper()
            and "BIFVARINFO" not in p.name.upper()
        ],
        key=lambda p: (-p.stat().st_size, len(str(p))),
    )
    if not hits:
        raise FileNotFoundError(f"No FLUXNET_FLUXMET_HH csv found for {station}")
    return hits[0]


def locate_bif(station: str) -> Path | None:
    root = ICOS_ROOT / station
    hits = sorted(
        [
            p
            for p in root.rglob("*BIF_*.csv")
            if "BIFVARINFO" not in p.name.upper()
            and "VARIABLES" not in p.name.upper()
        ],
        key=lambda p: (-p.stat().st_size, len(str(p))),
    )
    return hits[0] if hits else None


def locate_bifvarinfo(station: str) -> Path | None:
    root = ICOS_ROOT / station
    hits = sorted(
        [p for p in root.rglob("*BIFVARINFO_HH*.csv")],
        key=lambda p: (-p.stat().st_size, len(str(p))),
    )
    return hits[0] if hits else None


def _parse_bif_datetime(values: pd.Series) -> pd.Series:
    text = values.astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    out = pd.Series(pd.NaT, index=text.index, dtype="datetime64[ns]")
    for length, fmt in [(8, "%Y%m%d"), (10, "%Y%m%d%H"), (12, "%Y%m%d%H%M")]:
        mask = text.str.len().eq(length)
        out.loc[mask] = pd.to_datetime(text.loc[mask], format=fmt, errors="coerce")
    return out


def mean_heightc_table_from_bif(station: str) -> tuple[pd.DataFrame, Path | None]:
    bif = locate_bif(station)
    if bif is None:
        return pd.DataFrame(columns=["date", "height"]), None
    tab = pd.read_csv(bif)
    wide = tab.pivot_table(
        index="GROUP_ID", columns="VARIABLE", values="DATAVALUE", aggfunc="first"
    ).reset_index()
    required = {"HEIGHTC", "HEIGHTC_DATE", "HEIGHTC_STATISTIC"}
    if not required.issubset(wide.columns):
        return pd.DataFrame(columns=["date", "height"]), bif
    statistic = wide["HEIGHTC_STATISTIC"].astype(str).str.strip().str.casefold()
    rows = wide.loc[statistic.eq("mean")].copy()
    rows["date"] = _parse_bif_datetime(rows["HEIGHTC_DATE"])
    rows["height"] = pd.to_numeric(rows["HEIGHTC"], errors="coerce")
    rows = rows.loc[rows["date"].notna() & rows["height"].between(0.01, 5.0)]
    table = (
        rows.groupby("date", as_index=False)["height"].median().sort_values("date")
    )
    return table, bif


def median_heightc_from_bif(station: str, default: float = 0.50) -> tuple[float, dict]:
    table, bif = mean_heightc_table_from_bif(station)
    if table.empty:
        return default, {
            "heightc_source": "default_no_mean_heightc_in_bif",
            "heightc_m": default,
            "bif_file": path_text(bif) if bif is not None else None,
        }
    vals = table["height"]
    heightc = float(vals.median())
    return heightc, {
        "heightc_source": "BIF HEIGHTC mean-record median",
        "heightc_m": heightc,
        "heightc_n": int(len(vals)),
        "heightc_p10": float(vals.quantile(0.10)),
        "heightc_p90": float(vals.quantile(0.90)),
        "bif_file": path_text(bif),
    }


def heightc_series_from_bif(
    station: str, timestamps: pd.Series, default: float = 0.50
) -> tuple[np.ndarray, dict]:
    table, bif = mean_heightc_table_from_bif(station)
    if table.empty:
        values = np.full(len(timestamps), default, dtype=float)
        return values, {
            "heightc_source": "default_no_mean_heightc_in_bif",
            "heightc_m": default,
            "bif_file": path_text(bif) if bif is not None else None,
        }

    mode = os.environ.get("PMOST_HEIGHTC_MODE", "mean_climatology").strip().lower()
    if mode == "modis_height":
        from sklearn.ensemble import ExtraTreesRegressor
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

        modis_file = DATA_DIR / "108_external_icos_modis_state" / "external_icos_mod13q1_point_timeseries.csv"
        if not modis_file.exists():
            raise FileNotFoundError(f"MODIS vegetation-index table not found: {modis_file}")
        vi = pd.read_csv(modis_file)
        vi = vi.loc[vi["site_id"].eq(station)].copy()
        vi["calendar_date"] = pd.to_datetime(vi["calendar_date"], errors="coerce")
        vi_features = ["mod13_ndvi", "mod13_evi", "mod13_nirv"]
        for column in vi_features:
            vi[column] = pd.to_numeric(vi[column], errors="coerce")
        vi = vi.dropna(subset=["calendar_date", *vi_features]).sort_values("calendar_date")
        matched = pd.merge_asof(
            table.sort_values("date"),
            vi[["calendar_date", *vi_features]],
            left_on="date",
            right_on="calendar_date",
            direction="nearest",
            tolerance=pd.Timedelta(days=18),
        )
        matched["doy"] = matched["date"].dt.dayofyear
        matched["sin_doy"] = np.sin(2.0 * np.pi * matched["doy"] / 365.25)
        matched["cos_doy"] = np.cos(2.0 * np.pi * matched["doy"] / 365.25)
        model_features = [*vi_features, "sin_doy", "cos_doy"]
        matched = matched.dropna(subset=["height", *model_features]).copy()
        if len(matched) < 20 or matched["date"].dt.year.nunique() < 3:
            raise ValueError(f"Insufficient matched HEIGHTC-MODIS observations for {station}")

        model = ExtraTreesRegressor(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=3,
            max_features=0.8,
            random_state=42,
            n_jobs=-1,
        )
        x_height = matched[model_features]
        y_height = matched["height"]
        groups = matched["date"].dt.year
        cv_prediction = cross_val_predict(
            model, x_height, y_height, groups=groups, cv=LeaveOneGroupOut(), n_jobs=1
        )
        model.fit(x_height, y_height)

        vi["doy"] = vi["calendar_date"].dt.dayofyear
        vi["sin_doy"] = np.sin(2.0 * np.pi * vi["doy"] / 365.25)
        vi["cos_doy"] = np.cos(2.0 * np.pi * vi["doy"] / 365.25)
        vi["height"] = model.predict(vi[model_features])
        vi["height"] = vi["height"].clip(0.05, 3.0)
        ts = pd.to_datetime(timestamps, errors="coerce")
        target_days = ts.dt.normalize()
        source_days = vi["calendar_date"].dt.normalize().astype("int64").to_numpy(float)
        values = np.interp(
            target_days.astype("int64").to_numpy(float),
            source_days,
            vi["height"].to_numpy(float),
        )
        return values, {
            "heightc_source": "ExtraTrees model fitted to BIF mean HEIGHTC and MODIS vegetation indices",
            "heightc_mode": mode,
            "heightc_observations": int(len(matched)),
            "heightc_observation_years": int(groups.nunique()),
            "heightc_cv_scheme": "leave-one-year-out",
            "heightc_cv_r2": float(r2_score(y_height, cv_prediction)),
            "heightc_cv_rmse_m": float(mean_squared_error(y_height, cv_prediction) ** 0.5),
            "heightc_cv_mae_m": float(mean_absolute_error(y_height, cv_prediction)),
            "heightc_median_m": float(np.median(values)),
            "heightc_min_m": float(np.min(values)),
            "heightc_max_m": float(np.max(values)),
            "bif_file": path_text(bif),
            "modis_file": path_text(modis_file),
        }
    if mode == "mean_constant":
        height = float(table["height"].median())
        return np.full(len(timestamps), height, dtype=float), {
            "heightc_source": "BIF mean HEIGHTC median constant",
            "heightc_n": int(len(table)),
            "heightc_median_m": height,
            "heightc_min_m": height,
            "heightc_max_m": height,
            "bif_file": path_text(bif),
        }

    observations = table.copy()
    observations["doy"] = observations["date"].dt.dayofyear
    observations["doy_bin"] = ((observations["doy"] - 1) // 15) * 15 + 8
    anchors = observations.groupby("doy_bin", as_index=False)["height"].median()
    x = anchors["doy_bin"].to_numpy(float)
    y = anchors["height"].to_numpy(float)
    x_periodic = np.r_[x - 365.0, x, x + 365.0]
    y_periodic = np.r_[y, y, y]
    ts = pd.to_datetime(timestamps, errors="coerce")
    doy = ts.dt.dayofyear.fillna(183).to_numpy(float)
    values = np.interp(doy, x_periodic, y_periodic)
    year_specific_count = 0
    for year, year_obs in observations.groupby(observations["date"].dt.year):
        year_obs = year_obs.sort_values("doy").groupby("doy", as_index=False)["height"].median()
        if len(year_obs) < 2:
            continue
        target = ts.dt.year.eq(year).to_numpy() & np.isfinite(doy)
        within = target & (doy >= year_obs["doy"].min()) & (doy <= year_obs["doy"].max())
        if not within.any():
            continue
        values[within] = np.interp(
            doy[within], year_obs["doy"].to_numpy(float), year_obs["height"].to_numpy(float)
        )
        year_specific_count += int(within.sum())
    values = np.clip(values, 0.05, 2.50)
    return values, {
        "heightc_source": "BIF mean HEIGHTC 15-day climatology",
        "heightc_n": int(len(table)),
        "heightc_anchor_n": int(len(anchors)),
        "heightc_median_m": float(table["height"].median()),
        "heightc_min_m": float(values.min()),
        "heightc_max_m": float(values.max()),
        "heightc_anchor_doy": [int(v) for v in anchors["doy_bin"]],
        "heightc_anchor_values_m": [float(v) for v in anchors["height"]],
        "heightc_year_specific_rows": year_specific_count,
        "bif_file": path_text(bif),
    }


def observation_height_from_bifvarinfo(station: str, default: float = 2.50) -> tuple[float, dict]:
    path = locate_bifvarinfo(station)
    if path is None:
        return default, {"z_source": "default_no_bifvarinfo", "z_m": default}
    tab = pd.read_csv(path)
    wide = tab.pivot_table(
        index="GROUP_ID",
        columns="VARIABLE",
        values="DATAVALUE",
        aggfunc="first",
    )
    if not {"VAR_INFO_VARNAME", "VAR_INFO_HEIGHT"}.issubset(wide.columns):
        return default, {"z_source": "default_missing_varinfo_fields", "z_m": default, "bifvarinfo_file": path_text(path)}
    names = wide["VAR_INFO_VARNAME"].astype(str)
    heights = pd.to_numeric(wide["VAR_INFO_HEIGHT"], errors="coerce")
    mask = names.isin(["WS", "WS_F", "TA_F_MDS", "TA_F"]) & heights.between(1.5, 5.0)
    vals = heights[mask].dropna()
    if len(vals) == 0:
        return default, {"z_source": "default_no_ws_ta_height", "z_m": default, "bifvarinfo_file": path_text(path)}
    z = float(vals.median())
    return z, {
        "z_source": "BIFVARINFO WS/TA height median 1.5-5.0 m",
        "z_m": z,
        "z_n": int(len(vals)),
        "bifvarinfo_file": path_text(path),
    }


def build_station(station: str, features: list[str]) -> tuple[pd.DataFrame, dict]:
    hh = locate_hh_file(station)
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
    cols = [c for c in want if c in header]
    raw = pd.read_csv(hh, usecols=cols, na_values=[-9999, "-9999"])
    if "WS" not in raw.columns and "WS_F" in raw.columns:
        raw = raw.rename(columns={"WS_F": "WS"})
    elif "WS" in raw.columns and "WS_F" in raw.columns:
        raw["WS"] = raw["WS"].fillna(raw["WS_F"])
    raw = raw.rename(columns={"LW_IN_F": "LW_IN"})

    required = ["H_F_MDS", "TA_F_MDS", "PA_F", "WS", "SW_IN_F", "NETRAD", "G_F_MDS", "LW_IN", "LW_OUT"]
    missing_required = [c for c in required if c not in raw.columns]
    audit = {
        "station": station,
        "fluxnet_hh_file": path_text(hh),
        "raw_rows": int(len(raw)),
        "date_start": str(raw["TIMESTAMP_START"].min()),
        "date_end": str(raw["TIMESTAMP_START"].max()),
        "missing_required_columns": missing_required,
    }
    if missing_required:
        raise ValueError(f"{station} missing required columns: {missing_required}")

    audit["valid_counts"] = {c: int(raw[c].notna().sum()) for c in required}
    day = raw.loc[raw["SW_IN_F"] > 10].copy()
    audit["daytime_rows_sw_gt_10"] = int(len(day))
    day = day.dropna(subset=required)
    audit["common_complete_daytime_before_height"] = int(len(day))

    timestamps = pd.to_datetime(
        day["TIMESTAMP_START"].astype(str), format="%Y%m%d%H%M", errors="coerce"
    )
    heightc, h_audit = heightc_series_from_bif(station, timestamps)
    z_m, z_audit = observation_height_from_bifvarinfo(station)
    audit.update(h_audit)
    audit["observation_height"] = z_audit

    out = base.build_pmost(day, heightc, z_m)
    out = base.add_features(out)
    out["site_id"] = station
    out = out.replace([np.inf, -np.inf], np.nan)
    audit["built_rows_before_feature_fill"] = int(len(out))
    return out, audit


def run_station(station: str, train: pd.DataFrame, features: list[str], train_medians: pd.Series) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    test, audit = build_station(station, features)
    missing_features = []
    for f in features:
        if f not in test.columns:
            test[f] = train_medians.get(f, 0.0)
            missing_features.append(f)
        else:
            test[f] = test[f].fillna(train_medians.get(f, test[f].median()))
    test = test.dropna(subset=["H_F_MDS", "H_PMOST_iterative"] + features).copy()
    audit["final_rows"] = int(len(test))
    audit["missing_features_filled_from_train_median"] = missing_features

    state_cols = ["SW_IN_F", "available_energy", "USTAR", "TA_F_MDS", "T_rad_minus_TA", "H_PMOST_iterative", "HEIGHTC_m"]
    weights = sim.sim_weights(train, test, state_cols, gamma=1.50, min_w=0.35, max_w=3.0)
    audit["sim_weights"] = {k: float(v) for k, v in weights.items()}

    pred_res_path = sim.fit_pred(train, test, features, "residual_iterative", True, weights, seed=20260741)
    pred_dir_path = sim.fit_pred(train, test, features, "H_F_MDS", False, weights, seed=20260751)
    pred_fusion = 0.35 * pred_res_path + 0.65 * pred_dir_path

    test["H_residual_path"] = pred_res_path
    test["H_direct_path"] = pred_dir_path
    test["H_PMOST_RADS"] = pred_fusion

    rows = [
        {"station": station, "subset": "all_daytime", "model": "PMOST baseline", **base.metrics(test["H_F_MDS"], test["H_PMOST_iterative"])},
        {"station": station, "subset": "all_daytime", "model": "Residual path", **base.metrics(test["H_F_MDS"], test["H_residual_path"])},
        {"station": station, "subset": "all_daytime", "model": "Direct path", **base.metrics(test["H_F_MDS"], test["H_direct_path"])},
        {"station": station, "subset": "all_daytime", "model": "Fusion output", **base.metrics(test["H_F_MDS"], test["H_PMOST_RADS"])},
    ]
    if "H_F_MDS_QC" in test.columns:
        qc = test.loc[test["H_F_MDS_QC"] == 0].copy()
        audit["h_qc0_rows"] = int(len(qc))
        if len(qc) > 1000:
            rows.append({"station": station, "subset": "H_F_MDS_QC0", "model": "PMOST baseline", **base.metrics(qc["H_F_MDS"], qc["H_PMOST_iterative"])})
            rows.append({"station": station, "subset": "H_F_MDS_QC0", "model": "Fusion output", **base.metrics(qc["H_F_MDS"], qc["H_PMOST_RADS"])})

    return pd.DataFrame(rows), audit, test


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    features = cfg["features"]
    train = pd.read_csv(TRAIN_FILE)
    need_train = ["site_id", "H_F_MDS", "H_PMOST_iterative", "residual_iterative"] + features
    train = train.replace([np.inf, -np.inf], np.nan).dropna(subset=[c for c in need_train if c in train.columns]).copy()
    train_medians = train[features].median(numeric_only=True)

    all_metrics = []
    audits = {}
    keep_cols = [
        "timestamp",
        "H_F_MDS",
        "H_F_MDS_QC",
        "H_PMOST_iterative",
        "H_residual_path",
        "H_direct_path",
        "H_PMOST_RADS",
        "WS",
        "USTAR",
        "SW_IN_F",
        "NETRAD",
        "G_F_MDS",
        "TA_F_MDS",
        "T_rad_K",
        "T_rad_minus_TA",
        "available_energy",
        "HEIGHTC_m",
        "z_H_m",
    ]

    for station in STATIONS:
        print(f"RUN {station}", flush=True)
        metric_df, audit, pred = run_station(station, train, features, train_medians)
        all_metrics.append(metric_df)
        audits[station] = audit
        station_tag = station.lower().replace("-", "_")
        pred[[c for c in keep_cols if c in pred.columns]].to_csv(
            OUT_DIR / f"{station_tag}_external_predictions.csv",
            index=False,
        )
        print(metric_df.to_string(index=False), flush=True)

    metrics = pd.concat(all_metrics, ignore_index=True)
    metrics.to_csv(OUT_DIR / "icos_four_site_external_metrics.csv", index=False)
    (OUT_DIR / "icos_four_site_external_audit.json").write_text(
        json.dumps(audits, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("ALL DONE")
    print(metrics.to_string(index=False))
    print("out_dir", OUT_DIR)


if __name__ == "__main__":
    main()
