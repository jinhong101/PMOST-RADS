from package_paths import data_root, output_root, SOURCE_DIR
"""QC0 reference sensitivity and common-sample daytime energy balance."""
from itertools import combinations
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = output_root() / "wave2" / "03_ec"
OUT.mkdir(parents=True, exist_ok=True)
BASE = output_root() / "163_measured_h_qc0_strict_reanalysis"
SITES = ["DE-Geb", "DE-Kli", "US-CRT", "US-Ne1", "US-Ne2", "US-Ne3", "DE-RuS", "FR-Aur", "FR-EM2"]
RAW_VARS = ["H_F_MDS", "H_F_MDS_QC", "LE_F_MDS", "LE_F_MDS_QC", "LE_CORR",
            "H_CORR", "H_RANDUNC", "NETRAD", "G_F_MDS"]
PRED_VARS = ["H_PMOST_iterative", "H_fusion_unweighted"]
RAW_PATHS = {site: data_root() / "energy_closure" / f"{site}.csv" for site in SITES}


def load_sample():
    blocks = []
    for name, time_col, fmt in [
        ("cro6_qc0_strict_predictions.csv", "TIMESTAMP_START", "%Y%m%d%H%M"),
        ("external_qc0_strict_predictions.csv", "timestamp", "%Y-%m-%d %H:%M:%S"),
    ]:
        pred = pd.read_csv(BASE / name, usecols=["site_id", time_col, "H_F_MDS", *PRED_VARS])
        pred["ts"] = pd.to_datetime(pred.pop(time_col).astype(str).str.replace(r"\.0$", "", regex=True), format=fmt)
        for site, data in pred.groupby("site_id", sort=False):
            path = Path(RAW_PATHS[site])
            raw = pd.read_csv(path, usecols=["TIMESTAMP_START", "TIMESTAMP_END", *RAW_VARS],
                              na_values=[-9999, -9999.99, -6999])
            raw["ts"] = pd.to_datetime(raw.pop("TIMESTAMP_START").astype(str), format="%Y%m%d%H%M")
            end = pd.to_datetime(raw.pop("TIMESTAMP_END").astype(str), format="%Y%m%d%H%M")
            raw["seconds"] = (end - raw["ts"]).dt.total_seconds()
            data = data.merge(raw, on="ts", how="left", validate="one_to_one", suffixes=("", "_raw"))
            assert data["H_F_MDS"].equals(data["H_F_MDS_raw"]) and data["H_F_MDS_QC"].eq(0).all(), site
            assert data["seconds"].eq(3600 if site.startswith("US-Ne") else 1800).all(), site
            data["A"] = data["NETRAD"] - data["G_F_MDS"]
            blocks.append(data)
    result = pd.concat(blocks, ignore_index=True)
    assert len(result) == 474665
    return result


def error_stats(d):
    return dict(rmse=np.sqrt(np.mean(d ** 2)), bias=d.mean(), mae=d.abs().mean())


def macro(frame, keys):
    numbers = [c for c in frame.select_dtypes("number") if c not in {"n", "n_days", "n_positive_A"}]
    sizes = [c for c in ("n", "n_days", "n_positive_A") if c in frame]
    stats = {**{c: "mean" for c in numbers}, **{c: "sum" for c in sizes}}
    pooled = frame.groupby(keys, sort=False, as_index=False).agg(stats).assign(site_id="site_macro")
    return pd.concat([frame, pooled], ignore_index=True)


def run():
    sample = load_sample()
    ebr, refs, days, comparison = [], [], [], []
    for site in SITES:
        group = sample[sample.site_id.eq(site)]
        dataset = "ICOS" if site in SITES[6:] else "CRO-6"
        for qc, d in [("all_valid_LE", group), ("LE_QC0", group[group["LE_F_MDS_QC"].eq(0)])]:
            common = ["A", "H_F_MDS", "H_CORR", "LE_F_MDS", "LE_CORR", *PRED_VARS]
            d = d.dropna(subset=common).copy()
            positive = d[d["A"] > 0]
            uncertainty = d["H_RANDUNC"]
            ebr.append(dict(dataset=dataset, site_id=site, cohort=qc, n=len(d), n_positive_A=len(positive),
                EBR=((positive.H_F_MDS + positive.LE_F_MDS) * positive.seconds).sum() / (positive.A * positive.seconds).sum(),
                H_RANDUNC_median=uncertainty.median(), H_RANDUNC_P90=uncertainty.quantile(.9),
                H_RANDUNC_missing_fraction=uncertainty.isna().mean()))
            for ref in ("H_F_MDS", "H_CORR"):
                for model in PRED_VARS:
                    refs.append(dict(dataset=dataset, site_id=site, cohort=qc, reference=ref, model=model,
                                     n=len(d), **error_stats(d[model] - d[ref])))
            le = pd.DataFrame({
                "A_minus_H_EC": d.A - d.H_F_MDS,
                "A_minus_H_RADS": d.A - d.H_fusion_unweighted,
                "LE_F_MDS": d.LE_F_MDS,
                "LE_CORR": d.LE_CORR,
                "A_minus_H_PMOST": d.A - d.H_PMOST_iterative,
            }).mul(d.seconds / 2.45e6, axis=0)
            stamp = d.ts.dt.normalize().rename("date")
            daily = le.groupby(stamp).sum().assign(n_records=le.groupby(stamp).size())
            daily = daily[daily.n_records.ge(8)].reset_index().assign(dataset=dataset, site_id=site, cohort=qc)
            days.append(daily)
            for test, ref in combinations(le.columns, 2):
                comparison.append(dict(dataset=dataset, site_id=site, cohort=qc, estimate=test, reference=ref,
                    n_days=len(daily), estimate_mean=daily[test].mean(), ref_mean=daily[ref].mean(),
                    **error_stats(daily[test] - daily[ref])))
    ebr = macro(pd.DataFrame(ebr), ["dataset", "cohort"])
    refs = macro(pd.DataFrame(refs), ["dataset", "cohort", "reference", "model"])
    daily = pd.concat(days, ignore_index=True)
    comparison = macro(pd.DataFrame(comparison), ["dataset", "cohort", "estimate", "reference"])
    refs_wide = refs.pivot(index=["dataset", "site_id", "cohort", "reference"], columns="model", values="rmse").reset_index()
    refs_wide["RMSE_reduction"] = refs_wide[PRED_VARS[0]] - refs_wide[PRED_VARS[1]]
    context = refs_wide.merge(ebr, on=["dataset", "site_id", "cohort"], validate="many_to_one")
    for name, table in [("ebalance_and_randunc", ebr), ("H_reference_sensitivity", refs),
                        ("daily_equivalent_ET", daily), ("daily_ET_comparisons", comparison),
                        ("randunc_vs_RMSE_reduction", context)]:
        table.to_csv(OUT / f"{name}.csv", index=False)
    plot(ebr, refs, comparison)


def plot(ebr, refs, cmp):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelsize": 9})
    fs = (6.9, 2.6)
    colors = ["#245877", "#bc6940"]
    x = np.arange(len(SITES))
    for kind in ("closure", "reference_H", "daily_ET"):
        fig, ax = plt.subplots(figsize=fs, layout="constrained")
        ax.set_xticks(x, SITES, rotation=30, ha="right")
        for offset, cohort, color in zip([-.16, .16], ["all_valid_LE", "LE_QC0"], colors):
            if kind == "closure":
                table, metric, label = ebr, "EBR", "Energy balance ratio"
            elif kind == "reference_H":
                table = refs[(refs.reference == "H_CORR") & (refs.model == PRED_VARS[0])]
                metric, label = "bias", "PMOST bias vs. corrected H (W m⁻²)"
            else:
                table = cmp[(cmp.reference == "LE_F_MDS") & (cmp.estimate == "A_minus_H_RADS")]
                metric, label = "bias", "Daytime equivalent ET bias (mm)"
            values = table[table.cohort.eq(cohort) & table.site_id.isin(SITES)].set_index("site_id").reindex(SITES)[metric]
            ax.bar(x + offset, values, width=.29, color=color,
                   label="All valid LE" if cohort == "all_valid_LE" else "LE QC = 0")
        ax.axhline(1 if kind == "closure" else 0, lw=.6, color="#666666")
        ax.set_ylabel(label)
        ax.legend(frameon=False, loc="upper left", fontsize=7)
        fig.savefig(OUT / f"{kind}.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    run()
