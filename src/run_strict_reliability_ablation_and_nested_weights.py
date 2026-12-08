from __future__ import annotations
from package_paths import data_root, output_root

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

AGENT = Path(__file__).resolve().parent
BASE = output_root() / "163_measured_h_qc0_strict_reanalysis"
OUT = BASE / "165_strict_ablation_nested_weights"
OUT.mkdir(parents=True, exist_ok=True)
SITES = ["DE-Geb", "DE-Kli", "US-CRT", "US-Ne1", "US-Ne2", "US-Ne3"]
MEAD = ["US-Ne1", "US-Ne2", "US-Ne3"]
ALPHAS = np.round(np.arange(0, 1.0001, .05), 2)
COVS = np.array([1,.95,.90,.85,.80,.75,.70,.65,.60])
SEED = 20260731


def import_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


main = import_module(AGENT / "run_measured_h_qc0_strict_reanalysis.py", "strict_main_for_ablation")
core, moe, matched = main.core, main.moe, main.matched


def metric(y, p):
    y=np.asarray(y,float); p=np.asarray(p,float); ok=np.isfinite(y)&np.isfinite(p); y=y[ok];p=p[ok]
    e=p-y; sst=np.sum((y-y.mean())**2)
    return dict(n=len(y),R2=1-np.sum(e*e)/sst,RMSE=np.sqrt(np.mean(e*e)),MAE=np.mean(np.abs(e)),Bias=np.mean(e))


def macro_metric(frame, pred_col="pred"):
    rows=[]
    for s,g in frame.groupby("site_id",sort=True):
        m=metric(g.H_F_MDS,g[pred_col]);m["site_id"]=s;rows.append(m)
    sm=pd.DataFrame(rows)
    return {k:float(sm[k].mean()) for k in ["R2","RMSE","MAE","Bias"]}|{"n":int(sm.n.sum())}


def pair_predictions(train, features):
    cache=OUT/"strict_pair_path_predictions.pkl"
    audit_file=OUT/"strict_pair_path_training_audit.csv"
    if cache.exists(): return pd.read_pickle(cache), pd.read_csv(audit_file)
    parts=[]; audit=[]
    from itertools import combinations
    for j,(a,b) in enumerate(combinations(SITES,2)):
        trsites=[s for s in SITES if s not in {a,b}]
        tr=train[train.site_id.isin(trsites)]; te=train[train.site_id.isin([a,b])]
        w=np.ones(len(tr))
        pr=moe.fit_pred_weighted(tr,te,features,"residual_iterative",True,w,20265001+j)
        pdirect=moe.fit_pred_weighted(tr,te,features,"H_F_MDS",False,w,20265101+j)
        z=te[["site_id","TIMESTAMP_START","H_F_MDS"]].copy()
        z["TIMESTAMP_START"]=core.normalize_timestamp_start(z.TIMESTAMP_START)
        z["H_residual_pair"]=pr;z["H_direct_pair"]=pdirect
        z["excluded_site_a"]=a;z["excluded_site_b"]=b;parts.append(z)
        audit.append(dict(excluded_site_a=a,excluded_site_b=b,training_sites="|".join(trsites),train_n=len(tr),test_n=len(te),
                          seed_residual=20265001+j,seed_direct=20265101+j))
        print("PAIR",a,b,"done",flush=True)
    out=pd.concat(parts,ignore_index=True);out.to_pickle(cache);pd.DataFrame(audit).to_csv(audit_file,index=False)
    return out,pd.DataFrame(audit)


def nested_error_frames(base,pairs):
    result={}
    for outer in SITES:
        pieces=[]
        for other in [s for s in SITES if s!=outer]:
            g=pairs[((pairs.excluded_site_a==outer)&(pairs.excluded_site_b==other))|
                    ((pairs.excluded_site_a==other)&(pairs.excluded_site_b==outer))]
            g=g[g.site_id==other][["site_id","TIMESTAMP_START","H_F_MDS","H_residual_pair","H_direct_pair"]].copy()
            g["H_fusion_pair"]=.35*g.H_residual_pair+.65*g.H_direct_pair
            g["absolute_fusion_error"]=abs(g.H_fusion_pair-g.H_F_MDS)
            pieces.append(g[["site_id","TIMESTAMP_START","absolute_fusion_error"]])
        labels=pd.concat(pieces,ignore_index=True)
        src=base[base.site_id!=outer].drop(columns=["absolute_fusion_error"],errors="ignore").merge(
            labels,on=["site_id","TIMESTAMP_START"],validate="one_to_one")
        result[outer]=src
    return result


def global_cdf(target,cal):
    cal=np.sort(np.asarray(cal,float)); return np.searchsorted(cal,np.asarray(target,float),side="right")/len(cal)


def build_risk_components(cro,ext,nested,edges):
    bins=core.flux_bins(cro.H_fusion_unweighted,edges); ebins=core.flux_bins(ext.H_fusion_unweighted,edges)
    internal=[]; external=[]; audit=[]; component=0
    # Strict CRO-6 single-model components: outer target and calibration both excluded from risk training.
    for target in SITES:
        tm=(cro.site_id==target).to_numpy(); tf=cro.loc[tm]; nf=nested[target]
        for cal in [s for s in SITES if s!=target]:
            trsites=[s for s in SITES if s not in {target,cal}]
            model,n=core.fit_risk_model(nf,trsites,20264001+component)
            cm=(cro.site_id==cal).to_numpy()
            rt=core.raw_risk(model,tf); rc=core.raw_risk(model,cro.loc[cm])
            z=pd.DataFrame(dict(row_index=np.flatnonzero(tm),site_id=target,calibration_site=cal,
                                flux_bin=bins[tm],R1=rt,R2=global_cdf(rt,rc),
                                R3=core.empirical_cdf_by_bin(rt,bins[tm],rc,bins[cm])))
            internal.append(z); audit.append(dict(stage="internal",target_site=target,calibration_site=cal,
                                                  training_sites="|".join(trsites),train_n=n,seed=20264001+component))
            component+=1; print("RISK INTERNAL",target,cal,"done",flush=True)
    # Deployment components: each calibration station is held out of risk-model training.
    for fold,cal in enumerate(SITES):
        trsites=[s for s in SITES if s!=cal];model,n=core.fit_risk_model(cro,trsites,20262301+fold)
        cm=(cro.site_id==cal).to_numpy();rc=core.raw_risk(model,cro.loc[cm]);re=core.raw_risk(model,ext)
        external.append(pd.DataFrame(dict(row_index=np.arange(len(ext)),calibration_site=cal,flux_bin=ebins,
                          R1=re,R2=global_cdf(re,rc),R3=core.empirical_cdf_by_bin(re,ebins,rc,bins[cm]))))
        audit.append(dict(stage="external",target_site="ICOS",calibration_site=cal,training_sites="|".join(trsites),
                          train_n=n,seed=20262301+fold));print("RISK EXTERNAL",cal,"done",flush=True)
    return pd.concat(internal,ignore_index=True),pd.concat(external,ignore_index=True),pd.DataFrame(audit)


def selected_by_score(frame,score,c):
    idx=[]
    for (_,b),g in frame.assign(_score=score).groupby(["site_id","flux_bin"],sort=False):
        order=g.sort_values("_score",kind="mergesort").index.to_numpy();k=len(order) if c==1 else max(1,int(np.floor(len(order)*c+.5)))
        idx.append(order[:k])
    return np.concatenate(idx)


def all_coverage_metrics(frame, score):
    """Sort each site/bin once and reuse the order for every coverage."""
    work = frame.assign(_score=np.asarray(score, float))
    orders = []
    for _, g in work.groupby(["site_id", "flux_bin"], sort=False):
        orders.append(g.sort_values("_score", kind="mergesort").index.to_numpy())
    rows = []
    site_total = work.groupby("site_id").size().to_dict()
    for c in COVS:
        chosen = []
        for order in orders:
            k = len(order) if c == 1 else max(1, int(np.floor(len(order) * c + .5)))
            chosen.append(order[:k])
        ix = np.concatenate(chosen)
        selected = work.loc[ix]
        m = macro_metric(selected)
        actual = np.mean([len(g) / site_total[s] for s, g in selected.groupby("site_id")])
        rows.append((c, actual, m))
    return rows


def score_diagnostic(frame,score):
    err=abs(frame.pred-frame.H_F_MDS); return float(pd.Series(score).corr(pd.Series(err),method="spearman"))


def aurc(values,coverage):
    o=np.argsort(coverage);x=np.asarray(coverage)[o];y=np.asarray(values)[o]
    return float(np.trapezoid(y,x)/(x.max()-x.min()))


def evaluate_ablation(cro,ext,icomp,ecomp):
    cro=cro.reset_index(drop=True).copy();ext=ext.reset_index(drop=True).copy()
    cro["flux_bin"]=core.flux_bins(cro.H_fusion_unweighted,core.flux_edges(cro.H_fusion_unweighted));
    ext["flux_bin"]=core.flux_bins(ext.H_fusion_unweighted,core.flux_edges(cro.H_fusion_unweighted))
    cro["pred"]=cro.H_fusion_unweighted;ext["pred"]=ext.H_fusion_unweighted
    component_rows=[];curve_rows=[];fixed_rows=[]
    # R1-R3: evaluate every admissible single-model component, then summarize across components.
    for variant in ["R1","R2","R3"]:
        for dataset,base,comp in [("CRO-6",cro,icomp),("Independent ICOS",ext,ecomp)]:
            keys=["calibration_site"] if dataset.startswith("Independent") else ["site_id","calibration_site"]
            for key,g in comp.groupby(keys,sort=True):
                b=base.loc[g.row_index.to_numpy()].copy().reset_index(drop=True);score=g[variant].to_numpy();b["score"]=score
                ident="|".join(key) if isinstance(key,tuple) else str(key)
                rho=score_diagnostic(b,score)
                vals=[];covs=[]
                for c,actual,m in all_coverage_metrics(b,b.score):
                    curve_rows.append(dict(dataset=dataset,variant=variant,component=ident,target_coverage=c,actual_coverage=actual,**m));vals.append(m["RMSE"]);covs.append(actual)
                component_rows.append(dict(dataset=dataset,variant=variant,component=ident,Spearman_rho=rho,
                                           RMSE_AURC=aurc(vals,covs)))
    # R4: mean of bin-normalized components, one score per sample.
    r4c=icomp.groupby("row_index").R3.mean().reindex(range(len(cro))).to_numpy();r4e=ecomp.groupby("row_index").R3.mean().reindex(range(len(ext))).to_numpy()
    for dataset,b,score in [("CRO-6",cro,r4c),("Independent ICOS",ext,r4e)]:
        rho=score_diagnostic(b,score);vals=[];covs=[]
        for c,actual,m in all_coverage_metrics(b,score):
            curve_rows.append(dict(dataset=dataset,variant="R4",component="ensemble",target_coverage=c,actual_coverage=actual,**m));vals.append(m["RMSE"]);covs.append(actual)
        component_rows.append(dict(dataset=dataset,variant="R4",component="ensemble",Spearman_rho=rho,RMSE_AURC=aurc(vals,covs)))

    curves=pd.DataFrame(curve_rows);diagnostics=pd.DataFrame(component_rows)
    # Exact 85% comparison and same-count random reference from experiment 164.
    rnd=pd.read_csv(BASE/"164_fast_supplemental_experiments"/"random_retention_500_summary.csv")
    summaries=[]
    for (dataset,variant),g in curves[curves.target_coverage.eq(.85)].groupby(["dataset","variant"]):
        rr=rnd[(rnd.dataset==dataset)&(rnd.target_coverage.eq(.85))].iloc[0]
        summaries.append(dict(dataset=dataset,variant=variant,components=g.component.nunique(),coverage_mean=g.actual_coverage.mean(),
                              R2_mean=g.R2.mean(),RMSE_mean=g.RMSE.mean(),RMSE_min=g.RMSE.min(),RMSE_max=g.RMSE.max(),
                              MAE_mean=g.MAE.mean(),Bias_mean=g.Bias.mean(),random_RMSE_mean=rr.RMSE_mean,
                              RMSE_improvement_vs_random=rr.RMSE_mean-g.RMSE.mean(),
                              Spearman_rho_mean=diagnostics[(diagnostics.dataset==dataset)&(diagnostics.variant==variant)].Spearman_rho.mean(),
                              RMSE_AURC_mean=diagnostics[(diagnostics.dataset==dataset)&(diagnostics.variant==variant)].RMSE_AURC.mean()))
    summary=pd.DataFrame(summaries)

    # Strict fixed-threshold migration. R1-R3 use calibration-specific single-model thresholds.
    for variant in ["R1","R2","R3"]:
        for cal,eg in ecomp.groupby("calibration_site"):
            traincomp=icomp[icomp.calibration_site==cal]
            thresholds=traincomp.groupby("flux_bin")[variant].quantile(.85).to_dict()
            b=ext.loc[eg.row_index.to_numpy()].copy().reset_index(drop=True);sc=eg[variant].to_numpy();keep=sc<=b.flux_bin.map(thresholds).to_numpy()
            m=macro_metric(b.loc[keep]);fixed_rows.append(dict(dataset="Independent ICOS",variant=variant,component=cal,
                actual_coverage=np.mean([len(x)/len(b[b.site_id==s]) for s,x in b.loc[keep].groupby('site_id')]),**m))
    # R4 fixed thresholds from all CRO-6 cross-fitted ensemble scores.
    thresholds=pd.DataFrame({"bin":cro.flux_bin,"score":r4c}).groupby("bin").score.quantile(.85).to_dict()
    keep=r4e<=ext.flux_bin.map(thresholds).to_numpy();m=macro_metric(ext.loc[keep]);fixed_rows.append(dict(dataset="Independent ICOS",variant="R4",component="ensemble",
        actual_coverage=np.mean([len(x)/len(ext[ext.site_id==s]) for s,x in ext.loc[keep].groupby('site_id')]),**m))
    fixed=pd.DataFrame(fixed_rows)
    fixed_summary=fixed.groupby(["dataset","variant"]).agg(components=("component","nunique"),actual_coverage_mean=("actual_coverage","mean"),
        actual_coverage_min=("actual_coverage","min"),actual_coverage_max=("actual_coverage","max"),RMSE_mean=("RMSE","mean"),
        RMSE_min=("RMSE","min"),RMSE_max=("RMSE","max"),MAE_mean=("MAE","mean"),R2_mean=("R2","mean"),Bias_mean=("Bias","mean")).reset_index()
    return curves,diagnostics,summary,fixed,fixed_summary,r4c,r4e


def select_alpha(pred):
    rows=[]
    for a in ALPHAS:
        z=pred.copy();z["pred"]=a*z.H_residual+(1-a)*z.H_direct;m=macro_metric(z)
        rows.append(dict(alpha=a,**m))
    tab=pd.DataFrame(rows).sort_values(["RMSE","MAE"],kind="mergesort")
    # Third tie-breaker is absolute Bias.
    best=tab.assign(absBias=tab.Bias.abs()).sort_values(["RMSE","MAE","absBias","alpha"]).iloc[0]
    return float(best.alpha),pd.DataFrame(rows)


def nested_weights(cro,pairs,train,features):
    outer_rows=[];selection=[];curves=[]
    cro=cro.copy();cro["TIMESTAMP_START"]=core.normalize_timestamp_start(cro.TIMESTAMP_START)
    for outer in SITES:
        inn=[]
        for inner in [s for s in SITES if s!=outer]:
            g=pairs[(((pairs.excluded_site_a==outer)&(pairs.excluded_site_b==inner))|((pairs.excluded_site_a==inner)&(pairs.excluded_site_b==outer)))&(pairs.site_id==inner)]
            inn.append(g.rename(columns={"H_residual_pair":"H_residual","H_direct_pair":"H_direct"})[["site_id","H_F_MDS","H_residual","H_direct"]])
        inn=pd.concat(inn,ignore_index=True);a,tab=select_alpha(inn);tab["outer_site"]=outer;curves.append(tab)
        te=cro[cro.site_id==outer].copy();te["pred"]=a*te.H_residual_unweighted+(1-a)*te.H_direct_unweighted
        m=macro_metric(te);outer_rows.append(dict(outer_site=outer,selected_alpha=a,**m));selection.append(dict(outer_site=outer,selected_alpha=a,
            inner_sites="|".join([s for s in SITES if s!=outer]),inner_RMSE=float(tab.loc[tab.alpha==a,"RMSE"].iloc[0])))
    nested=pd.DataFrame(outer_rows);macro={k:nested[k].mean() for k in ["R2","RMSE","MAE","Bias"]};macro|={"outer_site":"site_macro","selected_alpha":np.nan,"n":int(nested.n.sum())}
    nested=pd.concat([nested,pd.DataFrame([macro])],ignore_index=True)
    return nested,pd.DataFrame(selection),pd.concat(curves,ignore_index=True)


def mead_nested(train,features):
    dev=[s for s in SITES if s not in MEAD];parts=[];audit=[]
    for j,inner in enumerate(dev):
        trsites=[s for s in dev if s!=inner];tr=train[train.site_id.isin(trsites)];te=train[train.site_id==inner];w=np.ones(len(tr))
        pr=moe.fit_pred_weighted(tr,te,features,"residual_iterative",True,w,20267001+j)
        pdirect=moe.fit_pred_weighted(tr,te,features,"H_F_MDS",False,w,20267101+j)
        parts.append(pd.DataFrame(dict(site_id=te.site_id,H_F_MDS=te.H_F_MDS,H_residual=pr,H_direct=pdirect)))
        audit.append(dict(inner_site=inner,training_sites="|".join(trsites),train_n=len(tr),seed_residual=20267001+j,seed_direct=20267101+j))
    a,curve=select_alpha(pd.concat(parts,ignore_index=True))
    mead=pd.read_csv(BASE/"mead_qc0_group_leaveout_predictions.csv").rename(columns={"H_residual_unweighted":"H_residual","H_direct_unweighted":"H_direct"})
    rows=[]
    for label,alpha in [("direct_path",0),("residual_path",1),("equal_fusion",.5),("fixed_fusion_0.35",.35),("nested_selected_fusion",a)]:
        z=mead.copy();z["pred"]=alpha*z.H_residual+(1-alpha)*z.H_direct;m=macro_metric(z);rows.append(dict(model=label,alpha=alpha,**m))
    return a,curve,pd.DataFrame(rows),pd.DataFrame(audit)


def main_run():
    manifest=json.loads((BASE/"measured_h_reanalysis_manifest.json").read_text(encoding="utf-8"));features=manifest["H_features"]
    train=pd.read_pickle(BASE/"_checkpoint_qc0_oof.pkl");ext=pd.read_pickle(BASE/"_checkpoint_qc0_external.pkl")
    train["TIMESTAMP_START"]=core.normalize_timestamp_start(train.TIMESTAMP_START)
    train["absolute_fusion_error"]=abs(train.H_fusion_unweighted-train.H_F_MDS)
    pairs,pairaudit=pair_predictions(train,features);nested=nested_error_frames(train,pairs)
    edges=core.flux_edges(train.H_fusion_unweighted)
    icomp_file=OUT/"strict_internal_risk_components.pkl";ecomp_file=OUT/"strict_external_risk_components.pkl"
    if icomp_file.exists() and ecomp_file.exists():
        icomp=pd.read_pickle(icomp_file);ecomp=pd.read_pickle(ecomp_file);riskaudit=pd.read_csv(OUT/"strict_risk_training_audit.csv")
    else:
        icomp,ecomp,riskaudit=build_risk_components(train,ext,nested,edges);icomp.to_pickle(icomp_file);ecomp.to_pickle(ecomp_file);riskaudit.to_csv(OUT/"strict_risk_training_audit.csv",index=False)
    curves,diag,summary,fixed,fixedsum,r4c,r4e=evaluate_ablation(train,ext,icomp,ecomp)
    curves.to_csv(OUT/"strict_R1_R4_coverage_curves.csv",index=False);diag.to_csv(OUT/"strict_R1_R4_diagnostics.csv",index=False)
    summary.to_csv(OUT/"strict_R1_R4_exact85_summary.csv",index=False);fixed.to_csv(OUT/"strict_R1_R4_external_fixed_threshold_components.csv",index=False)
    fixedsum.to_csv(OUT/"strict_R1_R4_external_fixed_threshold_summary.csv",index=False)
    np.savez_compressed(OUT/"strict_R4_scores.npz",cro6=r4c,external=r4e)
    nestedres,sel,wcurves=nested_weights(train,pairs,train,features);nestedres.to_csv(OUT/"nested_weight_outer_results.csv",index=False)
    sel.to_csv(OUT/"nested_weight_selected_alphas.csv",index=False);wcurves.to_csv(OUT/"nested_weight_inner_curves.csv",index=False)
    ma,mc,mr,maudit=mead_nested(train,features);mc.to_csv(OUT/"mead_nonmead_inner_weight_curve.csv",index=False);mr.to_csv(OUT/"mead_nested_weight_results.csv",index=False);maudit.to_csv(OUT/"mead_nested_weight_training_audit.csv",index=False)
    # External evaluation with a final weight selected only from CRO-6 OOF predictions.
    oof=train.rename(columns={"H_residual_unweighted":"H_residual","H_direct_unweighted":"H_direct"});fa,fc=select_alpha(oof)
    erows=[]
    for label,a in [("direct_path",0),("residual_path",1),("equal_fusion",.5),("fixed_fusion_0.35",.35),("CRO6_selected_fusion",fa)]:
        z=ext.copy();z["pred"]=a*z.H_residual_unweighted+(1-a)*z.H_direct_unweighted;erows.append(dict(model=label,alpha=a,**macro_metric(z)))
    pd.DataFrame(erows).to_csv(OUT/"external_weight_evaluation_CRO6_selected.csv",index=False);fc.to_csv(OUT/"CRO6_final_weight_selection_curve.csv",index=False)
    (OUT/"experiment_manifest.json").write_text(json.dumps(dict(seed=SEED,alphas=ALPHAS.tolist(),coverages=COVS.tolist(),
        single_model_ablation_summary="R1-R3 metrics are averaged across all admissible strict single-model calibration components; R4 is the multi-model ensemble.",
        external_weight_selected_from_CRO6_only=fa,mead_weight_selected_from_nonMead_only=ma),indent=2),encoding="utf-8")
    print("ABLAT85\n",summary.to_string(index=False));print("FIXED\n",fixedsum.to_string(index=False));print("NESTED\n",nestedres.to_string(index=False));print("MEAD\n",mr.to_string(index=False));print("EXTERNAL\n",pd.DataFrame(erows).to_string(index=False))


if __name__=="__main__": main_run()
