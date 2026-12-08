from package_paths import data_root, output_root
import csv
import argparse
import json
import math
from datetime import datetime
from pathlib import Path


DATA_ROOT = data_root()
FINAL_SITES = DATA_ROOT / "04_recommended_sites" / "final_model_site_dataset_details.csv"
BADM_SUMMARY = DATA_ROOT / "04_recommended_sites" / "badm_most_metadata_final23_summary.csv"
RAW_ROOT = DATA_ROOT / "02_raw_downloads"
OUT_DIR = output_root() / "07_pmost_pipeline"

MAIN_EPSILON = 0.98
MAIN_KB_INV = 7.0
EPSILON_GRID = [0.96, 0.97, 0.98, 0.99]
KB_INV_GRID = [1.0, math.log(10.0), 5.0, 7.0]

KAPPA = 0.40
CP = 1004.0
RD = 287.05
G = 9.81
SIGMA = 5.670374419e-8
DISPLACEMENT_COEFF = 0.67
Z0M_COEFF = 0.123
DAYTIME_SW_THRESHOLD = 10.0

MISSING = {"", "-9999", "-9999.0", "NaN", "nan"}
REQUIRED_BASE = ["H_F_MDS", "TA_F_MDS", "PA_F", "USTAR", "NETRAD", "SW_IN_F", "G_F_MDS", "LW_OUT"]


def parse_float(value):
    if value is None:
        return None
    value = str(value).strip()
    if value in MISSING:
        return None
    try:
        x = float(value)
    except ValueError:
        return None
    if math.isnan(x) or x == -9999:
        return None
    return x


def load_final_sites(path=FINAL_SITES):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_badm_params(path=BADM_SUMMARY):
    params = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            params[row["site_id"]] = row
    return params


def find_fullset(site_id, igbp):
    site_dir = RAW_ROOT / igbp / site_id
    candidates = sorted(site_dir.glob(f"FLX_{site_id}_FLUXNET2015_FULLSET_HH_*.csv"))
    if not candidates:
        candidates = sorted(site_dir.glob(f"FLX_{site_id}_FLUXNET2015_FULLSET_HR_*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No FULLSET HH/HR file found for {site_id} in {site_dir}")
    return candidates[-1]


def choose_column(header, candidates):
    for col in candidates:
        if col in header:
            return col
    return None


def psi_h(zeta):
    if zeta < 0:
        x = (1.0 - 16.0 * zeta) ** 0.25
        return 2.0 * math.log((1.0 + x * x) / 2.0)
    return -5.0 * zeta


def site_parameter_row(site, epsilon, kb_inv):
    hc = float(site["HEIGHTC_median_m"])
    z = float(site["H_height_median_m"])
    z_ustar = float(site["USTAR_height_median_m"])
    d = DISPLACEMENT_COEFF * hc
    z0m = Z0M_COEFF * hc
    z0h = z0m / math.exp(kb_inv)
    z_eff = z - d
    return {
        "site_id": site["site_id"],
        "igbp": site["igbp"],
        "country": site["country"],
        "HEIGHTC_m": hc,
        "z_H_m": z,
        "z_USTAR_m": z_ustar,
        "d_m": d,
        "z0m_m": z0m,
        "z0h_m": z0h,
        "z_minus_d_m": z_eff,
        "epsilon": epsilon,
        "kB_inv": kb_inv,
        "kappa": KAPPA,
        "d_coeff": DISPLACEMENT_COEFF,
        "z0m_coeff": Z0M_COEFF,
        "z_valid": z_eff > 0,
    }


def calc_row(values, site_params, epsilon, kb_inv):
    ta_k = values["TA_F_MDS"] + 273.15
    pa_pa = values["PA_F"] * 1000.0
    rho = pa_pa / (RD * ta_k)
    rad_arg = (values["LW_OUT"] - (1.0 - epsilon) * values["LW_IN"]) / (epsilon * SIGMA)
    if rad_arg <= 0:
        return None, "radiative_temperature_argument_nonpositive"
    t_rad = rad_arg ** 0.25

    z_eff = site_params["z_minus_d_m"]
    if z_eff <= 0:
        return None, "z_minus_d_nonpositive"
    z0h = site_params["z0m_m"] / math.exp(kb_inv)
    if z0h <= 0:
        return None, "z0h_nonpositive"
    ustar = values["USTAR"]
    if ustar <= 0:
        return None, "ustar_nonpositive"

    log_term = math.log(z_eff / z0h)
    rah_neutral = log_term / (KAPPA * ustar)
    if rah_neutral <= 0 or not math.isfinite(rah_neutral):
        return None, "rah_neutral_invalid"
    h_neutral = rho * CP * (t_rad - ta_k) / rah_neutral

    h_iter = h_neutral
    rah_iter = rah_neutral
    l_last = ""
    converged = False
    zeta_clipped_count = 0
    for _ in range(50):
        if abs(h_iter) < 1e-9:
            converged = True
            break
        l_obukhov = -(rho * CP * ta_k * (ustar ** 3)) / (KAPPA * G * h_iter)
        if not math.isfinite(l_obukhov) or abs(l_obukhov) < 1e-9:
            return None, "obukhov_length_invalid"
        zeta_raw = z_eff / l_obukhov
        zeta = max(min(zeta_raw, 2.0), -2.0)
        if zeta != zeta_raw:
            zeta_clipped_count += 1
        correction = psi_h(zeta)
        rah_iter = (log_term - correction) / (KAPPA * ustar)
        if rah_iter <= 0 or not math.isfinite(rah_iter):
            return None, "rah_iterative_invalid"
        h_new = rho * CP * (t_rad - ta_k) / rah_iter
        l_last = l_obukhov
        if abs(h_new - h_iter) < 0.01:
            h_iter = h_new
            converged = True
            break
        h_iter = h_new

    return {
        "H_PMOST_neutral": h_neutral,
        "H_PMOST_iterative": h_iter,
        "rah_neutral": rah_neutral,
        "rah_iterative": rah_iter,
        "T_rad_K": t_rad,
        "TA_K": ta_k,
        "rho": rho,
        "L": l_last,
        "iterative_converged": converged,
        "zeta_clipped_count": zeta_clipped_count,
    }, None


def empty_stats():
    return {"n": 0, "sum_obs": 0.0, "sum_obs2": 0.0, "sum_err": 0.0, "sum_abs": 0.0, "sum_sq": 0.0}


def update_stats(stats, obs, pred):
    err = pred - obs
    stats["n"] += 1
    stats["sum_obs"] += obs
    stats["sum_obs2"] += obs * obs
    stats["sum_err"] += err
    stats["sum_abs"] += abs(err)
    stats["sum_sq"] += err * err


def finalize_stats(stats):
    n = stats["n"]
    if n == 0:
        return {"n": 0, "rmse": "", "mae": "", "bias": "", "r2": ""}
    mean_obs = stats["sum_obs"] / n
    ss_tot = stats["sum_obs2"] - n * mean_obs * mean_obs
    r2 = 1.0 - stats["sum_sq"] / ss_tot if ss_tot > 0 else float("nan")
    return {
        "n": n,
        "rmse": math.sqrt(stats["sum_sq"] / n),
        "mae": stats["sum_abs"] / n,
        "bias": stats["sum_err"] / n,
        "r2": r2,
    }


def process_site(site, badm_row, predictions_writer):
    site_id = site["site_id"]
    igbp = site["igbp"]
    country = site["country"]
    fullset = find_fullset(site_id, igbp)
    main_params = site_parameter_row({**badm_row, "igbp": igbp, "country": country}, MAIN_EPSILON, MAIN_KB_INV)

    audit = {
        "site_id": site_id,
        "igbp": igbp,
        "country": country,
        "fullset_file": str(fullset),
        "total_rows": 0,
        "daytime_sw_in_gt10_rows": 0,
        "required_complete_rows": 0,
        "main_neutral_valid_rows": 0,
        "main_iterative_valid_rows": 0,
        "main_iterative_converged_rows": 0,
        "main_zeta_clipped_rows": 0,
        "missing_required_rows": 0,
        "radiative_temperature_argument_nonpositive": 0,
        "ustar_nonpositive": 0,
        "other_invalid_rows": 0,
    }
    main_stats_neutral = empty_stats()
    main_stats_iter = empty_stats()
    sens_stats = {}
    for eps in EPSILON_GRID:
        for kb in KB_INV_GRID:
            sens_stats[(eps, kb, "neutral")] = empty_stats()
            sens_stats[(eps, kb, "iterative")] = empty_stats()

    with fullset.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        lw_in_col = choose_column(header, ["LW_IN_F_MDS", "LW_IN_F"])
        ws_col = choose_column(header, ["WS_F", "WS"])
        missing_cols = [col for col in REQUIRED_BASE if col not in header]
        if lw_in_col is None:
            missing_cols.append("LW_IN_F_MDS/LW_IN_F")
        if ws_col is None:
            missing_cols.append("WS_F/WS")
        if missing_cols:
            raise RuntimeError(f"{site_id} missing columns: {missing_cols}")

        for row in reader:
            audit["total_rows"] += 1
            sw = parse_float(row["SW_IN_F"])
            if sw is None or sw <= DAYTIME_SW_THRESHOLD:
                continue
            audit["daytime_sw_in_gt10_rows"] += 1

            values = {}
            complete = True
            for col in REQUIRED_BASE:
                x = parse_float(row[col])
                if x is None:
                    complete = False
                    break
                values[col] = x
            if complete:
                values["LW_IN"] = parse_float(row[lw_in_col])
                values["WS"] = parse_float(row[ws_col])
                if values["LW_IN"] is None or values["WS"] is None:
                    complete = False
            if not complete:
                audit["missing_required_rows"] += 1
                continue
            audit["required_complete_rows"] += 1

            main_calc, reason = calc_row(values, main_params, MAIN_EPSILON, MAIN_KB_INV)
            if main_calc is None:
                audit[reason] = audit.get(reason, 0) + 1 if reason in audit else audit["other_invalid_rows"] + 1
                if reason not in audit:
                    audit["other_invalid_rows"] += 1
                continue
            obs = values["H_F_MDS"]
            audit["main_neutral_valid_rows"] += 1
            update_stats(main_stats_neutral, obs, main_calc["H_PMOST_neutral"])
            if main_calc["H_PMOST_iterative"] is not None:
                audit["main_iterative_valid_rows"] += 1
                update_stats(main_stats_iter, obs, main_calc["H_PMOST_iterative"])
            if main_calc["iterative_converged"]:
                audit["main_iterative_converged_rows"] += 1
            if main_calc["zeta_clipped_count"] > 0:
                audit["main_zeta_clipped_rows"] += 1

            predictions_writer.writerow({
                "site_id": site_id,
                "igbp": igbp,
                "country": country,
                "TIMESTAMP_START": row["TIMESTAMP_START"],
                "H_F_MDS": obs,
                "H_PMOST_neutral": main_calc["H_PMOST_neutral"],
                "H_PMOST_iterative": main_calc["H_PMOST_iterative"],
                "residual_neutral": obs - main_calc["H_PMOST_neutral"],
                "residual_iterative": obs - main_calc["H_PMOST_iterative"],
                "TA_F_MDS": values["TA_F_MDS"],
                "PA_F": values["PA_F"],
                "USTAR": values["USTAR"],
                "WS": values["WS"],
                "SW_IN_F": values["SW_IN_F"],
                "NETRAD": values["NETRAD"],
                "G_F_MDS": values["G_F_MDS"],
                "LW_IN": values["LW_IN"],
                "LW_OUT": values["LW_OUT"],
                "T_rad_K": main_calc["T_rad_K"],
                "rho": main_calc["rho"],
                "rah_neutral": main_calc["rah_neutral"],
                "rah_iterative": main_calc["rah_iterative"],
                "L": main_calc["L"],
                "iterative_converged": main_calc["iterative_converged"],
                "zeta_clipped_count": main_calc["zeta_clipped_count"],
                "epsilon": MAIN_EPSILON,
                "kB_inv": MAIN_KB_INV,
            })

            for eps in EPSILON_GRID:
                for kb in KB_INV_GRID:
                    calc, _ = calc_row(values, main_params, eps, kb)
                    if calc is None:
                        continue
                    update_stats(sens_stats[(eps, kb, "neutral")], obs, calc["H_PMOST_neutral"])
                    if calc["iterative_converged"]:
                        update_stats(sens_stats[(eps, kb, "iterative")], obs, calc["H_PMOST_iterative"])

    site_metric_rows = [
        {
            "site_id": site_id,
            "igbp": igbp,
            "country": country,
            "epsilon": MAIN_EPSILON,
            "kB_inv": MAIN_KB_INV,
            "method": "neutral",
            **finalize_stats(main_stats_neutral),
        },
        {
            "site_id": site_id,
            "igbp": igbp,
            "country": country,
            "epsilon": MAIN_EPSILON,
            "kB_inv": MAIN_KB_INV,
            "method": "iterative_stability",
            **finalize_stats(main_stats_iter),
        },
    ]
    sens_rows = []
    for (eps, kb, method), stats in sens_stats.items():
        sens_rows.append({
            "site_id": site_id,
            "igbp": igbp,
            "country": country,
            "epsilon": eps,
            "kB_inv": kb,
            "method": method,
            **finalize_stats(stats),
        })
    return main_params, audit, site_metric_rows, sens_rows


def write_methods_notes(paths, out_dir, badm_summary_path):
    text = f"""# Parameterized MOST physical baseline processing record

Run time: {datetime.now().isoformat(timespec='seconds')}

## Data sources

- Time-series data: FLUXNET2015 FULLSET HH/HR files.
- Site metadata: FLUXNET2015 AA-Flx BIF/BADM file summarized in `{Path(badm_summary_path).name}`.
- Reference sensible heat flux: `H_F_MDS`.

## Sample filtering

1. Records were processed at native half-hourly/hourly FLUXNET2015 resolution.
2. Daytime records were defined as `SW_IN_F > {DAYTIME_SW_THRESHOLD} W m-2`.
3. Missing values were identified as `-9999`, empty values, or non-numeric values.
4. A record was retained only when all required variables were simultaneously valid:
   `H_F_MDS`, `TA_F_MDS`, `PA_F`, `USTAR`, `NETRAD`, `SW_IN_F`, `G_F_MDS`, `LW_OUT`, `LW_IN_F_MDS/LW_IN_F`, and `WS_F/WS`.
5. A PMOST record was marked invalid if `USTAR <= 0`, `(z-d) <= 0`, the radiometric-temperature argument was non-positive, or aerodynamic resistance was non-positive.

## Parameterized MOST baseline

The baseline is named parameterized MOST physical baseline, not enhanced MOST, because it does not claim to improve MOST theory. It implements a literature-parameterized MOST-based baseline using FLUXNET/BADM variables and explicitly records empirical assumptions.

Main scenario:

- `epsilon = {MAIN_EPSILON}`
- `kB^-1 = {MAIN_KB_INV}`
- `d = {DISPLACEMENT_COEFF} h_c`
- `z0m = {Z0M_COEFF} h_c`
- `z0h = z0m / exp(kB^-1)`

Sensitivity scenarios:

- epsilon: {EPSILON_GRID}
- kB^-1: {KB_INV_GRID}

Both neutral and iterative-stability PMOST estimates were exported. The iterative version uses a Businger-Dyer type heat stability correction with zeta bounded to [-2, 2] as a numerical/validity safeguard; clipped records are counted in the audit file.

## Generated files

{chr(10).join('- ' + str(p) for p in paths)}
"""
    notes = out_dir / "pmost_methods_notes.md"
    notes.write_text(text, encoding="utf-8")
    return notes


def main():
    parser = argparse.ArgumentParser(description="Run PMOST baseline processing.")
    parser.add_argument("--final-sites", default=str(FINAL_SITES))
    parser.add_argument("--badm-summary", default=str(BADM_SUMMARY))
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_sites = load_final_sites(args.final_sites)
    badm = load_badm_params(args.badm_summary)

    predictions_path = out_dir / "pmost_predictions_all_sites_main_eps0p98_kB7.csv"
    site_params_path = out_dir / "pmost_site_parameters_main_eps0p98_kB7.csv"
    audit_path = out_dir / "pmost_preprocessing_audit.csv"
    metrics_path = out_dir / "pmost_metrics_by_site_main_eps0p98_kB7.csv"
    sensitivity_path = out_dir / "pmost_parameter_sensitivity.csv"
    manifest_path = out_dir / "pmost_run_manifest.json"

    prediction_fields = [
        "site_id", "igbp", "country", "TIMESTAMP_START", "H_F_MDS",
        "H_PMOST_neutral", "H_PMOST_iterative", "residual_neutral", "residual_iterative",
        "TA_F_MDS", "PA_F", "USTAR", "WS", "SW_IN_F", "NETRAD", "G_F_MDS",
        "LW_IN", "LW_OUT", "T_rad_K", "rho", "rah_neutral", "rah_iterative",
        "L", "iterative_converged", "zeta_clipped_count", "epsilon", "kB_inv",
    ]
    site_params = []
    audits = []
    metrics = []
    sensitivity = []
    with predictions_path.open("w", newline="", encoding="utf-8-sig") as pred_file:
        pred_writer = csv.DictWriter(pred_file, fieldnames=prediction_fields)
        pred_writer.writeheader()
        for site in final_sites:
            badm_row = badm[site["site_id"]]
            params, audit, site_metrics, sens_rows = process_site(site, badm_row, pred_writer)
            site_params.append(params)
            audits.append(audit)
            metrics.extend(site_metrics)
            sensitivity.extend(sens_rows)
            print(site["site_id"], "complete", audit["required_complete_rows"], "main", audit["main_iterative_valid_rows"])

    with site_params_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(site_params[0].keys()))
        writer.writeheader()
        writer.writerows(site_params)
    with audit_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(audits[0].keys()))
        writer.writeheader()
        writer.writerows(audits)
    with metrics_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        writer.writeheader()
        writer.writerows(metrics)
    with sensitivity_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(sensitivity[0].keys()))
        writer.writeheader()
        writer.writerows(sensitivity)

    notes_path = write_methods_notes(
        [predictions_path, site_params_path, audit_path, metrics_path, sensitivity_path],
        out_dir,
        args.badm_summary,
    )
    manifest = {
        "run_time": datetime.now().isoformat(timespec="seconds"),
        "site_count": len(final_sites),
        "main_epsilon": MAIN_EPSILON,
        "main_kB_inv": MAIN_KB_INV,
        "epsilon_grid": EPSILON_GRID,
        "kB_inv_grid": KB_INV_GRID,
        "daytime_sw_threshold": DAYTIME_SW_THRESHOLD,
        "outputs": [str(p) for p in [predictions_path, site_params_path, audit_path, metrics_path, sensitivity_path, notes_path]],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("OUTPUT_DIR", out_dir)
    print("MANIFEST", manifest_path)


if __name__ == "__main__":
    main()
