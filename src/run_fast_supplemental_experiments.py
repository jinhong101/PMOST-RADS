from __future__ import annotations
from package_paths import data_root, output_root

from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


BASE = output_root() / "163_measured_h_qc0_strict_reanalysis"
OUT = BASE / "164_fast_supplemental_experiments"
OUT.mkdir(parents=True, exist_ok=True)

COVERAGES = np.array([1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60])
ALPHAS = np.round(np.arange(0.0, 1.0001, 0.05), 2)
RANDOM_REPEATS = 500
BOOT_REPEATS = 1000
SEED = 20260731


def metric_from_sums(n, sse, sae, se, sy, sy2):
    if n <= 1:
        return dict(n=n, R2=np.nan, RMSE=np.nan, MAE=np.nan, Bias=np.nan)
    rmse = math.sqrt(sse / n)
    mae = sae / n
    bias = se / n
    sst = sy2 - sy * sy / n
    r2 = 1.0 - sse / sst if sst > 0 else np.nan
    return dict(n=int(n), R2=r2, RMSE=rmse, MAE=mae, Bias=bias)


def direct_metrics(y, p):
    e = p - y
    return metric_from_sums(len(y), np.sum(e * e), np.sum(np.abs(e)), np.sum(e), np.sum(y), np.sum(y * y))


def load_dataset(name: str):
    if name == "CRO-6":
        p = BASE / "cro6_qc0_strict_predictions.csv"
        time_col = "TIMESTAMP_START"
        usecols = ["site_id", time_col, "H_F_MDS", "H_residual_unweighted", "H_direct_unweighted",
                   "H_fusion_unweighted", "cro6_fixed_flux_regime_bin",
                   "cro6_percentile_ensemble_risk_score", "cro6_percentile_reliability_flag_q85"]
        df = pd.read_csv(p, usecols=usecols)
        df["date"] = pd.to_datetime(df[time_col].astype(str), format="%Y%m%d%H%M").dt.date
    else:
        p = BASE / "external_qc0_strict_predictions.csv"
        time_col = "timestamp"
        component_cols = [c for c in pd.read_csv(p, nrows=0).columns if c.startswith("percentile_component_calibrated_")]
        usecols = ["site_id", time_col, "H_F_MDS", "H_residual_unweighted", "H_direct_unweighted",
                   "H_fusion_unweighted", "cro6_fixed_flux_regime_bin",
                   "cro6_percentile_ensemble_risk_score", "cro6_percentile_reliability_flag_q85",
                   "cro6_raw_risk_score_six_model_mean_diagnostic"] + component_cols
        df = pd.read_csv(p, usecols=usecols)
        df["date"] = pd.to_datetime(df[time_col]).dt.date
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["H_F_MDS", "H_fusion_unweighted",
                                                              "cro6_fixed_flux_regime_bin",
                                                              "cro6_percentile_ensemble_risk_score"])
    return df


def exact_k(n: int, coverage: float):
    return n if coverage >= 1 else max(1, int(np.floor(n * coverage + 0.5)))


def risk_selected_indices(df, coverage):
    chosen = []
    for (_, _), g in df.groupby(["site_id", "cro6_fixed_flux_regime_bin"], sort=False):
        order = g.sort_values("cro6_percentile_ensemble_risk_score", kind="mergesort").index.to_numpy()
        chosen.append(order[:exact_k(len(order), coverage)])
    return np.concatenate(chosen)


def site_and_macro(df, idx, dataset, method, coverage, replicate=None):
    rows = []
    sub = df.loc[idx]
    for site, g in sub.groupby("site_id", sort=True):
        m = direct_metrics(g["H_F_MDS"].to_numpy(float), g["H_fusion_unweighted"].to_numpy(float))
        m.update(dataset=dataset, method=method, target_coverage=coverage, site_id=site,
                 actual_coverage=len(g) / (df["site_id"] == site).sum(), replicate=replicate)
        rows.append(m)
    sdf = pd.DataFrame(rows)
    macro = {c: sdf[c].mean() for c in ["R2", "RMSE", "MAE", "Bias", "actual_coverage"]}
    macro.update(dataset=dataset, method=method, target_coverage=coverage, site_id="site_macro",
                 n=int(sdf["n"].sum()), replicate=replicate)
    return sdf, pd.DataFrame([macro])


def random_curves(df, dataset):
    rng = np.random.default_rng(SEED + (0 if dataset == "CRO-6" else 1000))
    site_groups = {}
    for site, sdf in df.groupby("site_id", sort=True):
        groups = []
        for _, g in sdf.groupby("cro6_fixed_flux_regime_bin", sort=True):
            y = g["H_F_MDS"].to_numpy(float)
            e = g["H_fusion_unweighted"].to_numpy(float) - y
            groups.append((y, e))
        site_groups[site] = groups
    rows = []
    for rep in range(RANDOM_REPEATS):
        site_metrics = {c: [] for c in COVERAGES}
        for site, groups in site_groups.items():
            agg = {c: np.zeros(6, dtype=float) for c in COVERAGES}  # n,sse,sae,se,sy,sy2
            for y, e in groups:
                perm = rng.permutation(len(y))
                yp, ep = y[perm], e[perm]
                cs = [np.arange(1, len(y) + 1), np.cumsum(ep * ep), np.cumsum(np.abs(ep)),
                      np.cumsum(ep), np.cumsum(yp), np.cumsum(yp * yp)]
                for c in COVERAGES:
                    k = exact_k(len(y), c)
                    agg[c] += np.array([x[k - 1] for x in cs])
            for c in COVERAGES:
                m = metric_from_sums(*agg[c])
                m.update(dataset=dataset, method="same-count random retention", target_coverage=c,
                         site_id=site, replicate=rep,
                         actual_coverage=m["n"] / sum(len(y) for y, _ in groups))
                site_metrics[c].append(m)
        for c in COVERAGES:
            sdf = pd.DataFrame(site_metrics[c])
            row = {x: sdf[x].mean() for x in ["R2", "RMSE", "MAE", "Bias", "actual_coverage"]}
            row.update(dataset=dataset, method="same-count random retention", target_coverage=c,
                       site_id="site_macro", n=int(sdf["n"].sum()), replicate=rep)
            rows.append(row)
    return pd.DataFrame(rows)


def day_block_ci(df, dataset, risk_site_rows):
    rng = np.random.default_rng(SEED + (10 if dataset == "CRO-6" else 1010))
    out = []
    for c in COVERAGES:
        idx = risk_selected_indices(df, c)
        sub = df.loc[idx].copy()
        sub["e"] = sub["H_fusion_unweighted"] - sub["H_F_MDS"]
        daily = {}
        for site, g in sub.groupby("site_id", sort=True):
            d = g.groupby("date").agg(n=("e", "size"), sse=("e", lambda z: np.sum(z*z)),
                                        sae=("e", lambda z: np.sum(np.abs(z))), se=("e", "sum"),
                                        sy=("H_F_MDS", "sum"), sy2=("H_F_MDS", lambda z: np.sum(z*z))).to_numpy(float)
            daily[site] = d
        for rep in range(BOOT_REPEATS):
            sm = []
            for site, arr in daily.items():
                picked = arr[rng.integers(0, len(arr), len(arr))].sum(axis=0)
                sm.append(metric_from_sums(*picked))
            sm = pd.DataFrame(sm)
            out.append(dict(dataset=dataset, target_coverage=c, replicate=rep,
                            RMSE=sm["RMSE"].mean(), MAE=sm["MAE"].mean(),
                            R2=sm["R2"].mean(), Bias=sm["Bias"].mean()))
    boot = pd.DataFrame(out)
    summary = boot.groupby(["dataset", "target_coverage"])[["RMSE", "MAE", "R2", "Bias"]].quantile([.025, .975]).unstack()
    summary.columns = [f"{metric}_{'lo' if q == .025 else 'hi'}" for metric, q in summary.columns]
    return boot, summary.reset_index()


def aurc_table(risk_macro, random_reps):
    rows = []
    for dataset in risk_macro["dataset"].unique():
        r = risk_macro[risk_macro.dataset == dataset].sort_values("actual_coverage")
        for metric in ["RMSE", "MAE"]:
            area = np.trapz(r[metric], r["actual_coverage"]) / (r["actual_coverage"].max() - r["actual_coverage"].min())
            rr = []
            for _, g in random_reps[random_reps.dataset == dataset].groupby("replicate"):
                g = g.sort_values("actual_coverage")
                rr.append(np.trapz(g[metric], g["actual_coverage"]) / (g["actual_coverage"].max() - g["actual_coverage"].min()))
            rows.append(dict(dataset=dataset, metric=metric, risk_AURC=area,
                             random_AURC_mean=np.mean(rr), random_AURC_sd=np.std(rr, ddof=1),
                             relative_reduction_percent=(np.mean(rr)-area)/np.mean(rr)*100))
    return pd.DataFrame(rows)


def risk_coverage_experiment(datasets):
    risk_sites, risk_macros, random_all, boot_all, ci_all, workpoints = [], [], [], [], [], []
    for name, df in datasets.items():
        for c in COVERAGES:
            idx = risk_selected_indices(df, c)
            s, m = site_and_macro(df, idx, name, "risk-ranked retention", c)
            risk_sites.append(s); risk_macros.append(m)
        random = random_curves(df, name)
        random_all.append(random)
        boot, ci = day_block_ci(df, name, risk_sites)
        boot_all.append(boot); ci_all.append(ci)
        idx = df.index[df["cro6_percentile_reliability_flag_q85"].astype(int) == 1].to_numpy()
        s, m = site_and_macro(df, idx, name, "fixed CRO-6 q85 rule", .85)
        workpoints.append(pd.concat([s, m], ignore_index=True))
    risk_sites = pd.concat(risk_sites, ignore_index=True)
    risk_macros = pd.concat(risk_macros, ignore_index=True)
    random_all = pd.concat(random_all, ignore_index=True)
    boot_all = pd.concat(boot_all, ignore_index=True)
    ci_all = pd.concat(ci_all, ignore_index=True)
    workpoints = pd.concat(workpoints, ignore_index=True)
    random_summary = random_all.groupby(["dataset", "target_coverage"]).agg(
        actual_coverage_mean=("actual_coverage", "mean"), RMSE_mean=("RMSE", "mean"),
        RMSE_lo=("RMSE", lambda x: x.quantile(.025)), RMSE_hi=("RMSE", lambda x: x.quantile(.975)),
        MAE_mean=("MAE", "mean"), MAE_lo=("MAE", lambda x: x.quantile(.025)),
        MAE_hi=("MAE", lambda x: x.quantile(.975)), R2_mean=("R2", "mean"),
        Bias_mean=("Bias", "mean")).reset_index()
    aurc = aurc_table(risk_macros, random_all)
    risk_sites.to_csv(OUT / "risk_coverage_site_metrics.csv", index=False)
    risk_macros.to_csv(OUT / "risk_coverage_macro_metrics.csv", index=False)
    random_all.to_csv(OUT / "random_retention_500_macro_repetitions.csv", index=False)
    random_summary.to_csv(OUT / "random_retention_500_summary.csv", index=False)
    boot_all.to_csv(OUT / "risk_curve_day_block_bootstrap_1000.csv", index=False)
    ci_all.to_csv(OUT / "risk_curve_day_block_bootstrap_ci.csv", index=False)
    workpoints.to_csv(OUT / "fixed_q85_operating_point_metrics.csv", index=False)
    aurc.to_csv(OUT / "risk_coverage_aurc.csv", index=False)
    plot_risk_curves(risk_macros, random_summary, ci_all, workpoints)
    return risk_macros, random_summary, workpoints, aurc


def plot_risk_curves(risk, random, ci, workpoints):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"],
                         "font.size": 10, "axes.linewidth": 0.9, "svg.fonttype": "none",
                         "pdf.fonttype": 42, "mathtext.fontset": "custom",
                         "mathtext.rm": "Times New Roman",
                         "mathtext.it": "Times New Roman:italic",
                         "mathtext.bf": "Times New Roman:bold"})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), sharey=False)
    colors = {"CRO-6": "#19579A", "Independent ICOS": "#D97732"}
    for ax, dataset in zip(axes, ["CRO-6", "Independent ICOS"]):
        r = risk[risk.dataset == dataset].sort_values("actual_coverage")
        q = ci[ci.dataset == dataset].sort_values("target_coverage")
        rr = random[random.dataset == dataset].sort_values("actual_coverage_mean")
        ax.fill_between(q.target_coverage*100, q.RMSE_lo, q.RMSE_hi, color=colors[dataset], alpha=.12, linewidth=0)
        ax.plot(r.actual_coverage*100, r.RMSE, "o-", color=colors[dataset], lw=1.8, ms=4.2,
                label="Risk-ranked retention (95% CI)")
        ax.fill_between(rr.actual_coverage_mean*100, rr.RMSE_lo, rr.RMSE_hi, color="#9FA8B3", alpha=.18, linewidth=0)
        ax.plot(rr.actual_coverage_mean*100, rr.RMSE_mean, "s--", color="#747D88", lw=1.4, ms=3.5,
                label="Same-count random retention (95% interval)")
        wp = workpoints[(workpoints.dataset == dataset) & (workpoints.site_id == "site_macro")].iloc[0]
        ax.scatter(wp.actual_coverage*100, wp.RMSE, marker="*", s=75, color="#B23A48", edgecolor="white", lw=.5,
                   zorder=5, label=r"Fixed $\mathrm{q}_{0.85,\mathrm{k}}$ rule")
        ax.annotate(f"{wp.actual_coverage*100:.2f}%, {wp.RMSE:.2f}", (wp.actual_coverage*100, wp.RMSE),
                    xytext=(5, 0), textcoords="offset points", fontsize=8,
                    ha="left", va="center")
        ax.set_xlabel("Retained samples (%)")
        ax.set_ylabel(r"Site-mean RMSE (W·m$^{-2}$)")
        ax.set_xlim(58, 102)
        ax.tick_params(direction="in", top=False, right=False, width=.8, length=3)
        ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
        ax.legend(frameon=True, edgecolor="#777777", fontsize=6.8, loc="best",
                  handlelength=2.2, borderpad=.35, labelspacing=.3)
    axes[0].text(.5, -.23, "(a) CRO-6 cross-site predictions", ha="center", transform=axes[0].transAxes)
    axes[1].text(.5, -.23, "(b) Independent ICOS sites", ha="center", transform=axes[1].transAxes)
    fig.subplots_adjust(left=.09, right=.99, top=.98, bottom=.25, wspace=.28)
    for ext, kwargs in [("svg", {}), ("pdf", {}), ("png", {"dpi": 600})]:
        fig.savefig(OUT / f"risk_coverage_curves.{ext}", bbox_inches="tight", **kwargs)
    plt.close(fig)


def fusion_weight_experiment(datasets):
    rows = []
    for dataset, df in datasets.items():
        y = df["H_F_MDS"].to_numpy(float)
        hr = df["H_residual_unweighted"].to_numpy(float)
        hd = df["H_direct_unweighted"].to_numpy(float)
        for alpha in ALPHAS:
            pred = alpha * hr + (1-alpha) * hd
            temp = df[["site_id"]].copy(); temp["y"] = y; temp["p"] = pred
            site_rows = []
            for site, g in temp.groupby("site_id", sort=True):
                m = direct_metrics(g.y.to_numpy(), g.p.to_numpy())
                m.update(dataset=dataset, scope="site", site_id=site, alpha_residual=alpha)
                rows.append(m); site_rows.append(m)
            sm = pd.DataFrame(site_rows)
            macro = {k: sm[k].mean() for k in ["R2", "RMSE", "MAE", "Bias"]}
            macro.update(dataset=dataset, scope="site_macro", site_id="site_macro", alpha_residual=alpha,
                         n=int(sm.n.sum()))
            rows.append(macro)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fusion_weight_sensitivity_metrics.csv", index=False)
    opt = out[out.scope == "site_macro"].loc[out[out.scope == "site_macro"].groupby("dataset")["RMSE"].idxmin()]
    opt.to_csv(OUT / "fusion_weight_sensitivity_optima.csv", index=False)
    per_site = out[out.scope == "site"].loc[out[out.scope == "site"].groupby(["dataset", "site_id"])["RMSE"].idxmin()]
    per_site.to_csv(OUT / "fusion_weight_site_specific_optima_diagnostic.csv", index=False)
    plot_weight(out)
    return out, opt, per_site


def plot_weight(df):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 10,
                         "axes.linewidth": .9, "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.2, 3.15))
    for dataset, color, marker in [("CRO-6", "#19579A", "o"), ("Independent ICOS", "#D97732", "s")]:
        g = df[(df.dataset == dataset) & (df.scope == "site_macro")]
        ax.plot(g.alpha_residual, g.RMSE, marker=marker, ms=3.8, lw=1.7, color=color, label=dataset)
        best = g.loc[g.RMSE.idxmin()]
        ax.scatter(best.alpha_residual, best.RMSE, s=55, marker="*", color="#B23A48", zorder=5)
    ax.axvline(.35, ls="--", lw=1, color="#777777", label="Current weight (0.35)")
    ax.scatter([], [], s=55, marker="*", color="#B23A48", label="Minimum RMSE")
    ax.set_xlabel("Residual-correction path weight")
    ax.set_ylabel(r"Site-mean RMSE (W·m$^{-2}$)")
    ax.set_xlim(-.02, 1.02)
    ax.tick_params(direction="in", top=False, right=False)
    ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
    ax.legend(frameon=True, edgecolor="#777777", fontsize=8)
    fig.tight_layout(pad=.7)
    for ext, kwargs in [("svg", {}), ("pdf", {}), ("png", {"dpi": 600})]:
        fig.savefig(OUT / f"fusion_weight_sensitivity.{ext}", bbox_inches="tight", **kwargs)
    plt.close(fig)


def external_reliability_ablation(external):
    # Rapid diagnostic that can be computed from the saved strict external predictions.
    component_cols = [c for c in external.columns if c.startswith("percentile_component_calibrated_")]
    scores = {"R1 raw-risk mean": external["cro6_raw_risk_score_six_model_mean_diagnostic"],
              "R4 calibrated six-model mean": external["cro6_percentile_ensemble_risk_score"]}
    for c in component_cols:
        scores[f"R3 single calibrated model: {c.removeprefix('percentile_component_calibrated_')}"] = external[c]
    rows = []
    for name, score in scores.items():
        tmp = external.assign(_score=score).dropna(subset=["_score"])
        # Within each site/bin, retain the lowest 85% for scale-invariant comparison.
        idxs = []
        for (_, _), g in tmp.groupby(["site_id", "cro6_fixed_flux_regime_bin"], sort=False):
            idx = g.sort_values("_score", kind="mergesort").index.to_numpy()
            idxs.append(idx[:exact_k(len(idx), .85)])
        sel = tmp.loc[np.concatenate(idxs)]
        site = []
        for s, g in sel.groupby("site_id"):
            m = direct_metrics(g.H_F_MDS.to_numpy(float), g.H_fusion_unweighted.to_numpy(float))
            m.update(site_id=s, actual_coverage=len(g)/(tmp.site_id == s).sum())
            site.append(m)
        sm = pd.DataFrame(site)
        err = np.abs(tmp.H_fusion_unweighted - tmp.H_F_MDS)
        rho = tmp._score.corr(err, method="spearman")
        rows.append(dict(variant=name, Spearman_rho=rho, coverage=sm.actual_coverage.mean(),
                         RMSE=sm.RMSE.mean(), MAE=sm.MAE.mean(), R2=sm.R2.mean(), Bias=sm.Bias.mean(),
                         n=int(sm.n.sum())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "external_reliability_ablation_rapid_diagnostic.csv", index=False)
    return out


def main():
    datasets = {"CRO-6": load_dataset("CRO-6"), "Independent ICOS": load_dataset("Independent ICOS")}
    risk, random, wp, aurc = risk_coverage_experiment(datasets)
    weights, opt, siteopt = fusion_weight_experiment(datasets)
    ablation = external_reliability_ablation(datasets["Independent ICOS"])
    summary = {
        "data_rows": {k: len(v) for k, v in datasets.items()},
        "random_repeats": RANDOM_REPEATS,
        "day_block_bootstrap_repeats": BOOT_REPEATS,
        "seed": SEED,
        "coverage_grid": COVERAGES.tolist(),
        "weight_grid": ALPHAS.tolist(),
        "scope_note": "Weight experiment is a saved-prediction sensitivity diagnostic, not strict nested weight selection. Reliability ablation is external-only because saved QC0 CRO-6 predictions do not contain individual raw/component scores."
    }
    (OUT / "experiment_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("OUTPUT", OUT)
    print("\nFIXED Q85\n", wp[wp.site_id == "site_macro"].to_string(index=False))
    print("\nAURC\n", aurc.to_string(index=False))
    print("\nWEIGHT OPTIMA\n", opt.to_string(index=False))
    print("\nABLATION\n", ablation.to_string(index=False))


if __name__ == "__main__":
    main()
