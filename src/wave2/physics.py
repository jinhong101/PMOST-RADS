from package_paths import data_root, output_root, SOURCE_DIR
import ast
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = output_root() / "wave2" / "01_physics"
OUT.mkdir(parents=True, exist_ok=True)
DATA = data_root()
CODE = SOURCE_DIR
QC = output_root() / "163_measured_h_qc0_strict_reanalysis"


def load_solver(filename, names, replacements=()):
    # Load only solver functions and numeric constants, avoiding historical entry points.
    path = CODE / filename
    source = path.read_text(encoding="utf-8-sig")
    for old, new in replacements:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    tree = ast.parse(source)
    nodes = [
        node for node in tree.body if
        isinstance(node, ast.FunctionDef) and node.name in names
        or isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
    ]
    context = dict(np=np, pd=pd, math=math)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), context)
    return context


def calc_cro(frame, kb, eps, dc, zc):
    solver = CRO["calc_row"]
    geometry = {}
    pred, converged, clipped = [], [], []
    for ta, pressure, lw_out, lw_in, ustar, height, z in frame[
        ["TA_F_MDS", "PA_F", "LW_OUT", "LW_IN", "USTAR", "HEIGHTC_m", "z_H_m"]
    ].itertuples(index=False, name=None):
        params = geometry.get((height, z))
        if params is None:
            params = {"z_minus_d_m": z - dc * height, "z0m_m": zc * height}
            geometry[height, z] = params
        result, _ = solver(dict(TA_F_MDS=ta, PA_F=pressure, LW_OUT=lw_out,
                                LW_IN=lw_in, USTAR=ustar), params, eps, kb)
        pred.append(result["H_PMOST_iterative"] if result else np.nan)
        converged.append(result["iterative_converged"] if result else False)
        clipped.append(result["zeta_clipped_count"] > 0 if result else False)
    return pd.DataFrame(dict(pred=pred, converged=converged, clipped=clipped), index=frame.index)


def calc_icos(frame, kb, eps, dc, zc):
    ICOS.update(KB_INV=kb, EPSILON=eps, D_COEFF=dc, Z0M_COEFF=zc)
    cols = ["TA_F_MDS", "PA_F", "LW_OUT", "LW_IN", "WS", "NETRAD", "G_F_MDS", "H_F_MDS"]
    z = frame.z_H_m.to_numpy()
    assert np.array_equal(z, frame.z_USTAR_m.to_numpy())
    result = ICOS["build_pmost"](frame[cols], frame.HEIGHTC_m.to_numpy(), z)
    raw_m = zc * frame.HEIGHTC_m
    return pd.DataFrame(dict(
        pred=result.H_PMOST_iterative, converged=np.nan,
        clipped=result.audit_zeta_clip, z0m_floor=raw_m < .005,
        z0h_floor=result.z0m_m / np.exp(kb) < 1e-5,
        height_floor=z - result.d_m < 1.2 * result.z0m_m,
        denom_m_floor=result.audit_denom_m, denom_h_floor=result.audit_denom_h,
        ustar_limit=result.audit_ustar, monin_length_limit=result.audit_l,
        neutral_reset=result.audit_neutral,
        terminal_delta=result.audit_delta_h), index=frame.index)


def scores(frame):
    e = frame.pred - frame.H_F_MDS
    sst = ((frame.H_F_MDS - frame.H_F_MDS.mean())**2).sum()
    return dict(n=len(e), R2=1-(e**2).sum()/sst if sst else np.nan,
                RMSE=np.sqrt((e**2).mean()), MAE=e.abs().mean(), Bias=e.mean(),
                convergence_rate=frame.converged.mean(),
                fixed8_terminal_delta_lt_0p01_rate=(frame.terminal_delta < .01).mean()
                if "terminal_delta" in frame else np.nan)


CRO = load_solver("run_pmost_batch_pipeline.py", {"calc_row", "psi_h"})
ICOS = load_solver("run_icos_de_rus_external_validation_simstrong.py",
    {"build_pmost", "psi_m", "psi_h"}, (
        ('0.67 * out["HEIGHTC_m"]', 'D_COEFF * out["HEIGHTC_m"]'),
        ('0.123 * out["HEIGHTC_m"]', 'Z0M_COEFF * out["HEIGHTC_m"]'),
        ('    for _ in range(8):', '    flags = {key: np.zeros(len(out), bool) for key in ("zeta_clip", "denom_m", "denom_h", "ustar", "l", "neutral")}\n    for _ in range(8):\n        previous = H\n        flags["zeta_clip"] |= np.abs(zmd/L) > 5'),
        ('        denom_m = np.maximum(denom_m, 0.2)', '        flags["denom_m"] |= denom_m < .2\n        flags["ustar"] |= (KAPPA * ws / np.maximum(denom_m, .2) < .03) | (KAPPA * ws / np.maximum(denom_m, .2) > 5)\n        denom_m = np.maximum(denom_m, 0.2)'),
        ('        denom_h = np.maximum(denom_h, 0.2)', '        flags["denom_h"] |= denom_h < .2\n        denom_h = np.maximum(denom_h, 0.2)'),
        ('        L = np.clip(L, -1e6, 1e6)', '        flags["l"] |= np.abs(L) > 1e6\n        flags["neutral"] |= ~np.isfinite(L_new) | (np.abs(H) <= 1)\n        L = np.clip(L, -1e6, 1e6)'),
        ('    out["USTAR"] = ustar', '    for key, flag in flags.items():\n        out["audit_" + key] = flag\n    out["audit_delta_h"] = np.abs(H - previous)\n    out["USTAR"] = ustar'),
    ))


def main():
    sets = {}
    audits = []
    for dataset, ckpt, solver in [("CRO-6", "oof", calc_cro), ("ICOS", "external", calc_icos)]:
        frame = pd.read_pickle(QC / f"_checkpoint_qc0_{ckpt}.pkl")
        baseline = solver(frame, 7, .98, .67, .123)
        diff = baseline.pred - frame.H_PMOST_iterative
        assert diff.notna().all() and diff.abs().max() < 1e-10
        audits.append(dict(dataset=dataset, n=len(frame),
                           max_abs_difference=diff.abs().max(),
                           rmse_difference=np.sqrt((diff**2).mean())))
        sets[dataset] = frame, solver, baseline
    pd.DataFrame(audits).to_csv(OUT / "default_reproduction.csv", index=False)
    variants = [("kB", f"kB={k:.6g}", k, .98, .67, .123) for k in (3, 5, 7, 10, math.log(5), math.log(10))]
    variants += [("d/hc", f"d/hc={x}", 7, .98, x, .123) for x in (.536, .670, .804)]
    variants += [("z0m/hc", f"z0m/hc={x}", 7, .98, .67, x) for x in (.0984, .1230, .1476)]
    variants += [("emissivity", f"epsilon={x}", 7, x, .67, .123) for x in (.96, .97, .98, .99)]
    rows, flags, strata, bins = [], [], [], []
    for dataset, (frame, solver, baseline) in sets.items():
        frame = frame[["site_id", "H_F_MDS", "mod13_ndvi"]].join(frame.drop(columns=["site_id", "H_F_MDS", "mod13_ndvi"]))
        frame["ndvi_band"] = "missing"
        for site, g in frame.groupby("site_id"):
            v = g.mod13_ndvi
            lo, hi = v.quantile([1/3, 2/3])
            frame.loc[g.index, "ndvi_band"] = np.select([v.le(lo), v.le(hi), v.gt(hi)], ["low", "middle", "high"], default="missing")
            bins.append(dict(dataset=dataset, site_id=site, lower=lo, upper=hi))
        predictions = []
        for family, label, kb, eps, dc, zc in variants:
            result = baseline if (kb, eps, dc, zc) == (7, .98, .67, .123) else solver(frame, kb, eps, dc, zc)
            predictions.append(result)
            for site, part in result.groupby(frame.site_id):
                flags.append(dict(dataset=dataset, site_id=site, variant=label, n=len(part),
                    invalid_n=part.pred.isna().sum(),
                    **{k+"_n": int(part[k].sum()) for k in part if part[k].dtype == bool}))
        common = np.logical_and.reduce([np.isfinite(r.pred) for r in predictions])
        for (family, label, kb, eps, dc, zc), result in zip(variants, predictions):
            analysis = frame[["site_id", "H_F_MDS", "ndvi_band"]].join(result).loc[common]
            meta = dict(dataset=dataset, family=family, variant=label, kB=kb, epsilon=eps, d_coeff=dc, z0m_coeff=zc)
            site_rows = [dict(**meta, site_id=site, **scores(g)) for site, g in analysis.groupby("site_id")]
            rows.extend(site_rows)
            group = pd.DataFrame(site_rows)
            macro = group[list(scores(analysis))].mean().to_dict()
            macro["n"] = int(group.n.sum())
            rows.append(dict(**meta, site_id="site_macro", **macro))
            if family == "emissivity":
                for (site, band), g in analysis.groupby(["site_id", "ndvi_band"]):
                    strata.append(dict(**meta, site_id=site, ndvi_band=band, **scores(g)))
        print(dataset, "common n", int(common.sum()), flush=True)
    stats = pd.DataFrame(rows)
    stats.to_csv(OUT / "sensitivity_metrics.csv", index=False)
    pd.DataFrame(flags).to_csv(OUT / "solver_flags.csv", index=False)
    pd.DataFrame(strata).to_csv(OUT / "emissivity_ndvi_metrics.csv", index=False)
    pd.DataFrame(bins).to_csv(OUT / "ndvi_site_cutoffs.csv", index=False)
    stats.query('site_id == "site_macro"').to_csv(OUT / "macro_summary.csv", index=False)
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 2, figsize=(7, 4.8), layout="constrained")
    for idx, (dataset, summary) in enumerate(stats.query('site_id == "site_macro"').groupby("dataset")):
        for ax, family, x, name in [(axs[0,0], "kB", "kB", r"$kB^{-1}$"), (axs[0,1], "emissivity", "epsilon", "Emissivity"), (axs[1,0], "kB", "kB", r"$kB^{-1}$"), (axs[1,1], "emissivity", "epsilon", "Emissivity")]:
            metric = "RMSE" if ax in axs[0] else "Bias"
            sub = summary[summary.family.eq(family)].sort_values(x)
            ax.plot(sub[x], sub[metric], "o-", label=dataset, color=["#23649b", "#be5731"][idx], linewidth=1.4, markersize=3)
            ax.set(xlabel=name, ylabel=metric + " (W m$^{-2}$)")
    axs[0,0].legend(frameon=False)
    fig.savefig(OUT / "parameter_sensitivity.png", dpi=300)
    fig.savefig(OUT / "parameter_sensitivity.pdf")


if __name__ == "__main__":
    main()

