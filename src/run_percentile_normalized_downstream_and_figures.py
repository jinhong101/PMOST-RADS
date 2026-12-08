"""Downstream diagnostics and manuscript figures for scheme-A reliability."""

from __future__ import annotations
from package_paths import data_root, output_root

import importlib.util
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA_DIR = data_root()
AGENT_DIR = Path(__file__).resolve().parent
OUT_DIR = output_root() / "162_cro6_strict_nested_reliability"
FIG_DIR = OUT_DIR / "figures"
CRO6_FILE = OUT_DIR / "cro6_percentile_normalized_oof_predictions.csv"
EXTERNAL_FILE = OUT_DIR / "external3_percentile_normalized_fullperiod_predictions.csv"
SITES = ["DE-Geb", "DE-Kli", "US-CRT", "US-Ne1", "US-Ne2", "US-Ne3"]
EXTERNAL_SITES = ["DE-RuS", "FR-Aur", "FR-EM2"]
FLAG = "cro6_percentile_reliability_flag_q85"


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


scheme_a = import_module(
    AGENT_DIR / "run_cro6_percentile_normalized_reliability.py",
    "scheme_a_downstream_base",
)
matched = scheme_a.matched


GROUPS = {
    "Canopy state": ["HEIGHTC_m", "energy_height"],
    "Seasonal timing": ["doy_sin", "doy_cos"],
    "PMOST response state": ["H_PMOST_iterative", "pmost_available_energy_ratio"],
    "Thermal gradient": [
        "T_rad_minus_TA", "abs_T_rad_minus_TA", "energy_abs_tgrad"
    ],
    "Turbulence": ["USTAR"],
    "Energy input": ["SW_IN_F", "available_energy"],
}


def configure_style() -> None:
    # Preserve the manuscript's existing Times New Roman figure system.
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.linewidth": 0.85,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def metric(frame: pd.DataFrame) -> dict:
    x = frame["H_F_MDS"].to_numpy(float)
    y = frame["H_fusion_unweighted"].to_numpy(float)
    error = y - x
    return {
        "n": len(frame),
        "R2": float(1 - np.sum(error**2) / np.sum((x - x.mean()) ** 2)),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(np.abs(error))),
        "Bias": float(np.mean(error)),
    }


def site_comparison(cro6: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for site in SITES:
        full = cro6.loc[cro6["site_id"].eq(site)]
        selected = full.loc[full[FLAG].eq(1)]
        full_m = metric(full)
        selected_m = metric(selected)
        rows.append(
            {
                "site_id": site,
                "coverage_pct": 100 * len(selected) / len(full),
                **{f"full_{k}": v for k, v in full_m.items()},
                **{f"selected_{k}": v for k, v in selected_m.items()},
                "delta_R2": selected_m["R2"] - full_m["R2"],
                "delta_RMSE": selected_m["RMSE"] - full_m["RMSE"],
                "delta_MAE": selected_m["MAE"] - full_m["MAE"],
            }
        )
    return pd.DataFrame(rows)


def random_retention_control(cro6: pd.DataFrame, repeats: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(20260711)
    groups = []
    for _, index in cro6.groupby(["site_id", "cro6_fixed_flux_regime_bin"]).groups.items():
        idx = np.asarray(list(index), dtype=int)
        groups.append((idx, int(cro6.loc[idx, FLAG].sum())))
    rows = []
    for repeat in range(repeats):
        mask = np.zeros(len(cro6), dtype=bool)
        for idx, keep_n in groups:
            if keep_n:
                mask[rng.choice(idx, size=keep_n, replace=False)] = True
        station_metrics = []
        for site in SITES:
            use = cro6.loc[mask & cro6["site_id"].eq(site).to_numpy()]
            station_metrics.append(metric(use))
        rows.append(
            {
                "repeat": repeat + 1,
                "station_macro_R2": np.mean([x["R2"] for x in station_metrics]),
                "station_macro_RMSE": np.mean([x["RMSE"] for x in station_metrics]),
                "station_macro_MAE": np.mean([x["MAE"] for x in station_metrics]),
                "station_macro_Bias": np.mean([x["Bias"] for x in station_metrics]),
                "pooled_coverage": float(mask.mean()),
            }
        )
    return pd.DataFrame(rows)


def external_random_retention_control(
    external: pd.DataFrame, repeats: int = 500
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match the selected count within each external site and fixed flux bin."""
    rng = np.random.default_rng(20260722)
    groups = []
    for (site, flux_bin), index in external.groupby(
        ["site_id", "cro6_fixed_flux_regime_bin"]
    ).groups.items():
        idx = np.asarray(list(index), dtype=int)
        keep_n = int(external.loc[idx, FLAG].sum())
        groups.append((site, int(flux_bin), idx, keep_n))

    rows = []
    for repeat in range(repeats):
        mask = np.zeros(len(external), dtype=bool)
        for _, _, idx, keep_n in groups:
            if keep_n == len(idx):
                mask[idx] = True
            elif keep_n > 0:
                mask[rng.choice(idx, size=keep_n, replace=False)] = True
        for site in EXTERNAL_SITES:
            site_mask = external["site_id"].eq(site).to_numpy()
            use = external.loc[mask & site_mask]
            rows.append(
                {
                    "repeat": repeat + 1,
                    "site_id": site,
                    "coverage_pct": 100 * len(use) / int(site_mask.sum()),
                    **metric(use),
                }
            )
    repeats_frame = pd.DataFrame(rows)

    summary_rows = []
    for site in EXTERNAL_SITES:
        full = external.loc[external["site_id"].eq(site)]
        selected = full.loc[full[FLAG].eq(1)]
        random_site = repeats_frame.loc[repeats_frame["site_id"].eq(site)]
        full_metric = metric(full)
        selected_metric = metric(selected)
        summary_rows.append(
            {
                "site_id": site,
                "coverage_pct": 100 * len(selected) / len(full),
                "full_R2": full_metric["R2"],
                "full_RMSE": full_metric["RMSE"],
                "full_MAE": full_metric["MAE"],
                "random_R2_mean": random_site["R2"].mean(),
                "random_R2_sd": random_site["R2"].std(ddof=1),
                "random_RMSE_mean": random_site["RMSE"].mean(),
                "random_RMSE_sd": random_site["RMSE"].std(ddof=1),
                "random_RMSE_q025": random_site["RMSE"].quantile(0.025),
                "random_RMSE_q975": random_site["RMSE"].quantile(0.975),
                "random_MAE_mean": random_site["MAE"].mean(),
                "random_MAE_sd": random_site["MAE"].std(ddof=1),
                "risk_R2": selected_metric["R2"],
                "risk_RMSE": selected_metric["RMSE"],
                "risk_MAE": selected_metric["MAE"],
                "RMSE_gain_vs_random": (
                    random_site["RMSE"].mean() - selected_metric["RMSE"]
                ),
                "RMSE_empirical_p_one_sided": (
                    1 + int((random_site["RMSE"] <= selected_metric["RMSE"]).sum())
                ) / (repeats + 1),
            }
        )

    per_repeat_macro = (
        repeats_frame.groupby("repeat", as_index=False)
        .agg(
            coverage_pct=("coverage_pct", "mean"),
            R2=("R2", "mean"),
            RMSE=("RMSE", "mean"),
            MAE=("MAE", "mean"),
            Bias=("Bias", "mean"),
        )
    )
    full_metrics = [
        metric(external.loc[external["site_id"].eq(site)]) for site in EXTERNAL_SITES
    ]
    selected_metrics = [
        metric(
            external.loc[
                external["site_id"].eq(site) & external[FLAG].eq(1)
            ]
        )
        for site in EXTERNAL_SITES
    ]
    selected_rmse = float(np.mean([item["RMSE"] for item in selected_metrics]))
    summary_rows.append(
        {
            "site_id": "site_mean",
            "coverage_pct": float(
                np.mean(
                    [
                        100
                        * external.loc[
                            external["site_id"].eq(site), FLAG
                        ].mean()
                        for site in EXTERNAL_SITES
                    ]
                )
            ),
            "full_R2": float(np.mean([item["R2"] for item in full_metrics])),
            "full_RMSE": float(np.mean([item["RMSE"] for item in full_metrics])),
            "full_MAE": float(np.mean([item["MAE"] for item in full_metrics])),
            "random_R2_mean": per_repeat_macro["R2"].mean(),
            "random_R2_sd": per_repeat_macro["R2"].std(ddof=1),
            "random_RMSE_mean": per_repeat_macro["RMSE"].mean(),
            "random_RMSE_sd": per_repeat_macro["RMSE"].std(ddof=1),
            "random_RMSE_q025": per_repeat_macro["RMSE"].quantile(0.025),
            "random_RMSE_q975": per_repeat_macro["RMSE"].quantile(0.975),
            "random_MAE_mean": per_repeat_macro["MAE"].mean(),
            "random_MAE_sd": per_repeat_macro["MAE"].std(ddof=1),
            "risk_R2": float(np.mean([item["R2"] for item in selected_metrics])),
            "risk_RMSE": selected_rmse,
            "risk_MAE": float(np.mean([item["MAE"] for item in selected_metrics])),
            "RMSE_gain_vs_random": per_repeat_macro["RMSE"].mean() - selected_rmse,
            "RMSE_empirical_p_one_sided": (
                1 + int((per_repeat_macro["RMSE"] <= selected_rmse).sum())
            ) / (repeats + 1),
        }
    )
    return repeats_frame, pd.DataFrame(summary_rows)


def add_timestamp(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["TIMESTAMP_START"] = scheme_a.normalize_timestamp_start(out["TIMESTAMP_START"])
    out["timestamp"] = pd.to_datetime(
        out["TIMESTAMP_START"].str[:12], format="%Y%m%d%H%M", errors="coerce"
    )
    return out


def raw_risk_model_shap(cro6: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize SHAP values from the strict nested raw-risk models."""
    shap_path = OUT_DIR / "cro6_strict_nested_raw_risk_shap.npy"
    feature_path = OUT_DIR / "cro6_strict_nested_raw_risk_shap_features.json"
    contributions = np.load(shap_path)
    import json

    features = json.loads(feature_path.read_text(encoding="utf-8"))
    if features != list(matched.RISK_FEATURES):
        raise RuntimeError("Strict nested SHAP feature order mismatch")
    if contributions.shape != (len(cro6), len(features)):
        raise RuntimeError(
            f"Strict nested SHAP shape mismatch: {contributions.shape}"
        )
    if not np.isfinite(contributions).all():
        raise RuntimeError("Missing strict nested raw-risk SHAP contributions")
    low = cro6[FLAG].eq(0).to_numpy()
    mean_abs = np.mean(np.abs(contributions[low]), axis=0)
    feature = pd.DataFrame(
        {"feature": features, "mean_abs_contribution": mean_abs}
    )
    feature["share_percent"] = (
        100 * feature["mean_abs_contribution"] / feature["mean_abs_contribution"].sum()
    )
    grouped_rows = []
    for group, columns in GROUPS.items():
        grouped_rows.append(
            {
                "driver_group": group,
                "mean_abs_contribution": feature.loc[
                    feature["feature"].isin(columns), "mean_abs_contribution"
                ].sum(),
            }
        )
    grouped = pd.DataFrame(grouped_rows)
    grouped["share_percent"] = (
        100 * grouped["mean_abs_contribution"] / grouped["mean_abs_contribution"].sum()
    )
    feature["low_confidence_n"] = int(low.sum())
    grouped["low_confidence_n"] = int(low.sum())
    feature["interpretation_scope"] = "underlying raw risk models"
    grouped["interpretation_scope"] = "underlying raw risk models"
    return (
        feature.sort_values("share_percent", ascending=False),
        grouped.sort_values("share_percent", ascending=False),
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(
        FIG_DIR / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white"
    )
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_scatter_panels(
    frame: pd.DataFrame, sites: list[str], stem: str, figsize: tuple,
    rows: int, columns: int,
) -> pd.DataFrame:
    selected = frame.loc[frame[FLAG].eq(1)]
    fig, axes = plt.subplots(rows, columns, figsize=figsize, sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    lo, hi = -100.0, 350.0
    ticks = np.arange(-100, 351, 50)
    rng = np.random.default_rng(20260721)
    rows_out = []
    for index, (ax, site) in enumerate(zip(axes, sites)):
        full_site = frame.loc[frame["site_id"].eq(site)]
        group = selected.loc[selected["site_id"].eq(site)]
        result = metric(group)
        coverage = len(group) / len(full_site)
        rows_out.append({"site": site, "coverage": coverage, **result})
        reference = group["H_F_MDS"].to_numpy(float)
        estimate = group["H_fusion_unweighted"].to_numpy(float)
        draw_n = min(5000, len(group))
        draw = rng.choice(len(group), size=draw_n, replace=False)
        ax.scatter(
            reference[draw], estimate[draw], s=3.2, color="#78AAD3",
            alpha=0.24, edgecolors="none", rasterized=True,
        )
        ax.plot([lo, hi], [lo, hi], color="#4F5963", lw=0.9, ls=(0, (4, 3)))
        qlo, qhi = np.quantile(reference, [0.01, 0.99])
        slope, intercept = np.polyfit(reference, estimate, 1)
        xx = np.linspace(max(lo, qlo), min(hi, qhi), 100)
        ax.plot(xx, slope * xx + intercept, color="#0F4D92", lw=1.45)
        ax.text(
            0.03, 0.97,
            f"RMSE = {result['RMSE']:.2f}\nMAE = {result['MAE']:.2f}\n"
            f"Bias = {result['Bias']:.2f}\n$\\mathrm{{R}}^2$ = {result['R2']:.3f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.2,
            linespacing=1.10,
            bbox={"boxstyle": "square,pad=0.24", "facecolor": "white",
                  "edgecolor": "#7D8994", "linewidth": 0.6, "alpha": 0.95},
        )
        ax.set_title(site, fontsize=10.5, pad=5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.grid(False)
        ax.tick_params(direction="in", length=3.8, width=0.8, top=False, right=False)
        if index // columns == rows - 1:
            ax.set_xlabel(r"Reference $\mathrm{H}$ ($\mathrm{W}\cdot\mathrm{m}^{-2}$)")
        if index % columns == 0:
            ax.set_ylabel(r"PMOST-RADS $\mathrm{H}$ ($\mathrm{W}\cdot\mathrm{m}^{-2}$)")
    fig.subplots_adjust(
        left=0.075, right=0.99, bottom=0.10 if rows == 2 else 0.15,
        top=0.96, wspace=0.20, hspace=0.23,
    )
    save_figure(fig, stem)
    return pd.DataFrame(rows_out)


def plot_random_comparison(
    cro6: pd.DataFrame, comparison: pd.DataFrame, random_summary: pd.DataFrame
) -> None:
    selected_r2 = comparison["selected_R2"].mean()
    selected_rmse = comparison["selected_RMSE"].mean()
    full_r2 = comparison["full_R2"].mean()
    full_rmse = comparison["full_RMSE"].mean()
    coverage = comparison["coverage_pct"].mean()
    values = {
        "r2": np.array(
            [full_r2, random_summary.loc["station_macro_R2", "mean"], selected_r2]
        ),
        "rmse": np.array(
            [full_rmse, random_summary.loc["station_macro_RMSE", "mean"], selected_rmse]
        ),
    }
    labels = ["All samples", "Random retention", "Reliability-screened"]
    colors = ["#A9B5C2", "#D2D9E1", "#0F4D92"]
    x = np.arange(3)
    fig, axes = plt.subplots(1, 2, figsize=(8.65, 4.15))
    panels = [
        (axes[0], values["r2"], r"Site-mean $\mathrm{R}^2$", (0.838, 0.856), "{:.4f}"),
        (axes[1], values["rmse"], r"Site-mean RMSE (W$\cdot$m$^{-2}$)", (24.5, 29.3), "{:.2f}"),
    ]
    for ax, vals, ylabel, ylim, formatter in panels:
        bars = ax.bar(x, vals, width=0.58, color=colors, edgecolor="#4D5964", lw=0.75)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, labels)
        ax.tick_params(axis="x", labelsize=8.8)
        ax.set_ylim(*ylim)
        ax.grid(False)
        ax.tick_params(direction="in", top=False, right=False)
        value_pad = 0.025 * (ylim[1] - ylim[0])
        coverage_y = ylim[0] + 0.045 * (ylim[1] - ylim[0])
        for bar, value, cov in zip(bars, vals, [100.0, coverage, coverage]):
            ax.text(
                bar.get_x() + bar.get_width() / 2, value + value_pad,
                formatter.format(value), ha="center", va="bottom", fontsize=9.2,
            )
            ax.text(
                bar.get_x() + bar.get_width() / 2, coverage_y, f"{cov:.1f}%",
                ha="center", va="bottom", fontsize=8.8,
            )
    axes[0].text(0.5, -0.145, "(a) Accuracy", transform=axes[0].transAxes, ha="center")
    axes[1].text(0.5, -0.145, "(b) Error magnitude", transform=axes[1].transAxes, ha="center")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.97, bottom=0.19, wspace=0.29)
    save_figure(fig, "Figure8_schemeA_q85_random_retention_comparison")


def plot_raw_risk_shap(grouped: pd.DataFrame) -> None:
    data = grouped.sort_values("share_percent", ascending=True)
    palette = {
        "Energy input": "#42949E", "Canopy state": "#748FA3",
        "PMOST response state": "#9A4D8E", "Turbulence": "#D77845",
        "Thermal gradient": "#5D9480", "Seasonal timing": "#3775BA",
    }
    fig, ax = plt.subplots(figsize=(5.05, 3.25))
    y = np.arange(len(data))
    bars = ax.barh(
        y, data["share_percent"], height=0.56,
        color=[palette[x] for x in data["driver_group"]],
        edgecolor="white", linewidth=0.5,
    )
    ax.set_yticks(y, data["driver_group"])
    ax.set_xlabel("Relative contribution to raw risk prediction (%)")
    upper = max(42.5, float(data["share_percent"].max()) + 5)
    ax.set_xlim(0, upper)
    ax.grid(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(direction="in", top=False, right=False)
    for bar, value in zip(bars, data["share_percent"]):
        ax.text(value + 0.45, bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%", va="center", fontsize=9.4)
    fig.subplots_adjust(left=0.31, right=0.97, top=0.97, bottom=0.19)
    save_figure(fig, "Figure9_schemeA_q85_raw_risk_SHAP_driver_composition")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()
    cro6 = pd.read_csv(CRO6_FILE)
    external = pd.read_csv(EXTERNAL_FILE)

    comparison = site_comparison(cro6)
    comparison.to_csv(OUT_DIR / "cro6_schemeA_q85_site_comparison.csv", index=False)

    print("RANDOM RETENTION CONTROL", flush=True)
    random = random_retention_control(cro6)
    random.to_csv(OUT_DIR / "cro6_schemeA_q85_random_retention_500.csv", index=False)
    random_summary = random.drop(columns=["repeat"]).agg(["mean", "std"]).T
    random_summary.to_csv(OUT_DIR / "cro6_schemeA_q85_random_retention_summary.csv")

    print("EXTERNAL RANDOM RETENTION CONTROL", flush=True)
    external_random, external_random_summary = external_random_retention_control(
        external
    )
    external_random.to_csv(
        OUT_DIR / "external_schemeA_q85_random_retention_500_by_site.csv",
        index=False,
    )
    external_random_summary.to_csv(
        OUT_DIR / "external_schemeA_q85_random_retention_summary.csv", index=False
    )

    print("LOAD STRICT NESTED RAW-RISK SHAP", flush=True)
    feature, grouped = raw_risk_model_shap(cro6)
    feature.to_csv(OUT_DIR / "cro6_schemeA_q85_raw_risk_feature_SHAP.csv", index=False)
    grouped.to_csv(OUT_DIR / "cro6_schemeA_q85_raw_risk_group_SHAP.csv", index=False)

    print("PLOT FIGURES", flush=True)
    fig7 = plot_scatter_panels(
        cro6, SITES, "Figure7_schemeA_q85_CRO6_regular_use",
        figsize=(11.4, 7.4), rows=2, columns=3,
    )
    fig7.to_csv(OUT_DIR / "Figure7_schemeA_q85_metrics.csv", index=False)
    plot_random_comparison(cro6, comparison, random_summary)
    plot_raw_risk_shap(grouped)
    fig10 = plot_scatter_panels(
        external, EXTERNAL_SITES, "Figure10_schemeA_q85_external_regular_use",
        figsize=(10.9, 4.0), rows=1, columns=3,
    )
    fig10.to_csv(OUT_DIR / "Figure10_schemeA_q85_metrics.csv", index=False)

    print("SITE COMPARISON", flush=True)
    print(comparison.to_string(index=False), flush=True)
    print("RANDOM SUMMARY", flush=True)
    print(random_summary.to_string(), flush=True)
    print("EXTERNAL RANDOM SUMMARY", flush=True)
    print(external_random_summary.to_string(index=False), flush=True)
    print("RAW-RISK SHAP GROUPS", flush=True)
    print(grouped.to_string(index=False), flush=True)
    print("FIGURE 10", flush=True)
    print(fig10.to_string(index=False), flush=True)
    print("WROTE", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
