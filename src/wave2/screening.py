from package_paths import data_root, output_root, SOURCE_DIR
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = output_root() / "wave2"
ROOT.mkdir(parents=True, exist_ok=True)
DATA = data_root()
QC = output_root() / "163_measured_h_qc0_strict_reanalysis"
SITES = ["DE-Geb","DE-Kli","US-CRT","US-Ne1","US-Ne2","US-Ne3"]
TRAP = getattr(np, "trapezoid", np.trapz)
H = "H_F_MDS"
paths = {"CRO-6":"cro6_qc0_strict_predictions.csv","Mead":"mead_qc0_group_leaveout_predictions.csv","ICOS":"external_qc0_strict_predictions.csv"}
frames = {k:pd.read_csv(QC/v,dtype={"TIMESTAMP_START":str}) for k,v in paths.items()}
fusion = "H_fusion_unweighted"
direct = "H_direct_unweighted"
baseline = "H_PMOST_iterative"
risk = "cro6_percentile_ensemble_risk_score"
plt.rcParams.update({"font.family":["Arial","DejaVu Sans"],"font.size":8,"pdf.fonttype":42,"savefig.dpi":450})

def out(n):
    d = ROOT / n
    d.mkdir(exist_ok=True)
    return d

def curves(rows, df, scores, group, target):
    errors=(df.pred-df[H]).to_numpy()**2
    for label, score in scores.items():
        # deterministic pseudorandom tie break shared by every comparator
        tie=pd.util.hash_pandas_object(df.TIMESTAMP_START,index=False).to_numpy()
        ix=np.lexsort((tie,np.asarray(score)))
        for c in np.linspace(.6,1,9):
            n=int(np.floor(len(ix)*c+.5))
            rows.append(dict(group=group,site_id=target,method=label,requested=c,actual=n/len(ix),n=n,RMSE=np.sqrt(errors[ix[:n]].mean())))

def summary(d,rows):
    f=pd.DataFrame(rows)
    f.to_csv(d/"risk_coverage.csv",index=False)
    groups=["group","site_id","method"]
    s=f.groupby(groups).apply(lambda x:TRAP(x.RMSE,x.actual)/(x.actual.max()-x.actual.min()),include_groups=False)
    s.rename("npAURC").reset_index().to_csv(d/"npAURC.csv",index=False)
    fig,ax=plt.subplots(figsize=(5.4,3.2))
    for name,g in f.groupby("method"):
        j=g.groupby("requested").RMSE.mean()
        ax.plot(j.index,j,label=name,marker="o",ms=2)
    ax.set(xlabel="Sample retention",ylabel="Site-mean RMSE (W m⁻²)")
    ax.legend(fontsize=7);fig.tight_layout();fig.savefig(d/"risk_coverage.png");plt.close(fig)

def qhat(r,level=.9):
    k=int(np.ceil((len(r)+1)*level))
    return np.partition(r,k-1)[k-1] if k<=len(r) else np.inf

def conformal():
    d=out("04_conformal")
    pair=pd.read_pickle(QC/"165_strict_ablation_nested_weights/strict_pair_path_predictions.pkl")
    pair["pred"]=.35*pair.H_residual_pair+.65*pair.H_direct_pair
    pair.TIMESTAMP_START=pair.TIMESTAMP_START.astype(str)
    cro=frames["CRO-6"]
    rows, diagnostics=[],[]
    def evaluate(cal,test,group,site,cs):
        edges=np.quantile(cal.pred,np.linspace(0,1,9))[1:-1]
        cb=np.searchsorted(edges,cal.pred);tb=np.searchsorted(edges,test.pred)
        e=abs(cal.pred-cal[H]).to_numpy()
        global_q=qhat(e)
        limits=np.array([qhat(e[cb==i]) if (cb==i).sum()>=30 else global_q for i in range(8)])
        scores={"Global":np.full(len(test),global_q),"Mondrian":limits[tb]}
        for name,w in scores.items():
            diagnostics.append(dict(group=group,site_id=site,calibration_site=cs,method=name,n=len(test),calibration_n=len(cal),nominal=.9,coverage=np.mean(abs(test.pred-test[H])<=w),mean_width=2*w.mean(),median_width=2*np.median(w),bin_n=";".join(map(str,np.bincount(cb,minlength=8)))))
        if group=="CRO-6 paired":
            scores["Archived RADS ranking"]=test[risk]
            curves(rows,test,scores,group,site)
    for i,site in enumerate(SITES):
        cs=SITES[(i+3)%6]
        a,b=sorted([site,cs])
        g=pair[(pair.excluded_site_a==a)&(pair.excluded_site_b==b)]
        te=g[g.site_id==site].merge(cro[["site_id","TIMESTAMP_START",risk]],on=["site_id","TIMESTAMP_START"],validate="one_to_one")
        assert len(te)==(g.site_id==site).sum()>0
        evaluate(g[g.site_id==cs],te,"CRO-6 paired",site,cs)
    for site,g in frames["ICOS"].groupby("site_id"):
        evaluate(cro.rename(columns={fusion:"pred"}),g.rename(columns={fusion:"pred"}),"ICOS OOF empirical",site,"CRO-6 OOF")
    pd.DataFrame(diagnostics).to_csv(d/"interval_statistics.csv",index=False)
    summary(d,rows)

def pooled():
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(SOURCE_DIR))
    import run_strict_reliability_ablation_and_nested_weights as src
    d=out("05_ecdf")
    cro=pd.read_pickle(QC/"_checkpoint_qc0_oof.pkl")
    cro.TIMESTAMP_START=src.core.normalize_timestamp_start(cro.TIMESTAMP_START)
    saved=frames["CRO-6"][["site_id","TIMESTAMP_START","cro6_fixed_flux_regime_bin"]]
    cro=cro.drop(columns="cro6_fixed_flux_regime_bin",errors="ignore").merge(saved,on=["site_id","TIMESTAMP_START"],validate="one_to_one")
    assert len(cro)==len(saved)
    pair=pd.read_pickle(QC/"165_strict_ablation_nested_weights/strict_pair_path_predictions.pkl")
    nested=src.nested_error_frames(cro,pair)
    rows, diag=[],[]
    bincol="cro6_fixed_flux_regime_bin"
    for i,site in enumerate(SITES):
        refs=[s for s in [SITES[(i+1)%6],SITES[(i+3)%6]]]
        trains=[s for s in SITES if s not in [site,*refs]]
        seed=20261121+i
        model,n=src.core.fit_risk_model(nested[site],trains,seed)
        tg=cro[cro.site_id==site].rename(columns={fusion:"pred"})
        raw=src.core.raw_risk(model,tg.rename(columns={"pred":fusion}))
        scores={}
        cuts={}
        for ref in refs:
            cal=cro[cro.site_id==ref]
            r=src.core.raw_risk(model,cal)
            b=cal[bincol].to_numpy()
            t=tg[bincol].to_numpy()
            scores[ref]=src.core.empirical_cdf_by_bin(raw,t,r,b)
            cuts[ref]=src.core.empirical_cdf_by_bin(r,b,r,b)
        pooled_score=(scores[refs[0]]+scores[refs[1]])/2
        comps={"Single reference A":scores[refs[0]],"Single reference B":scores[refs[1]],"Pooled equal-site":pooled_score}
        curves(rows,tg,comps,"CRO-6",site)
        errors=(tg.pred-tg[H]).to_numpy()
        for k,sc in comps.items():
            keep=sc<=.85
            diag.append(dict(site_id=site,reference_A=refs[0],reference_B=refs[1],training_sites=";".join(trains),train_n=n,seed=seed,method=k,score_error_spearman=pd.Series(sc).corr(pd.Series(abs(errors)),method="spearman"),score_vs_pooled_spearman=pd.Series(sc).corr(pd.Series(pooled_score),method="spearman"),workpoint_rule="CDF <= 0.85",realized_retention=keep.mean(),RMSE=np.sqrt(np.mean(errors[keep]**2)),n=int(keep.sum())))
    pd.DataFrame(diag).to_csv(d/"workpoint_statistics.csv",index=False)
    summary(d,rows)

def figures():
    d=out("06_tables_figures")
    rows=[]
    for ds,frame in frames.items():
        for site,g in frame.groupby("site_id"):
            y=g[H].to_numpy()
            for label,col in {"PMOST":baseline,"Residual":"H_residual_unweighted","Direct":direct,"Fusion":fusion}.items():
                e=g[col].to_numpy()-y
                rows.append(dict(dataset=ds,site_id=site,model=label,n=len(g),mean_H=y.mean(),R2=1-sum(e*e)/sum((y-y.mean())**2),RMSE=np.sqrt(np.mean(e*e)),MAE=np.mean(abs(e)),Bias=e.mean()))
    f=pd.DataFrame(rows)
    mac=f.groupby(["dataset","model"],as_index=False).agg({"n":"sum","mean_H":"mean","R2":"mean","RMSE":"mean","MAE":"mean","Bias":"mean"}).assign(site_id="Site macro")
    f=pd.concat([f,mac],ignore_index=True)
    f["rRMSE_percent"]=100*f.RMSE/f.mean_H
    cols=["dataset","site_id","model","n","R2","RMSE","MAE","Bias"]
    f.loc[f.model.ne("PMOST"),cols].to_csv(d/"site_model_metrics.csv",index=False)
    f[["dataset","site_id","model","n","mean_H","RMSE","rRMSE_percent"]].to_csv(d/"mean_H_relative_RMSE.csv",index=False)
    cro=frames["CRO-6"]
    lo=np.floor(cro[[H,baseline,direct]].min().min()/100)*100
    hi=np.ceil(cro[[H,baseline,direct]].max().max()/100)*100
    for col,label,name in [(baseline,"PMOST","Fig3_PMOST_vs_EC"),(direct,"Direct LightGBM","FigS_direct_vs_EC")]:
        fig,axes=plt.subplots(2,3,figsize=(7.2,5.5),sharex=True,sharey=True)
        fig.subplots_adjust(left=.11,right=.86,bottom=.11,top=.94,wspace=.20,hspace=.32)
        for i,(site,ax) in enumerate(zip(SITES,axes.flat)):
            g=cro[cro.site_id==site]
            x=g[H]; y=g[col]
            art=ax.hexbin(x,y,gridsize=65,extent=(lo,hi,lo,hi),mincnt=1,norm=LogNorm(1,3000),cmap="viridis",rasterized=True)
            ax.plot([lo,hi],[lo,hi],ls="--",color="#aa4b28",lw=.8)
            tail=(x>=x.quantile(.995)) | (y>=y.quantile(.995))
            ax.scatter(x[tail],y[tail],s=4,facecolors="none",edgecolors="#222222",lw=.25,alpha=.55,rasterized=True)
            ax.set(xlim=(lo,hi),ylim=(lo,hi),title=f"({chr(97+i)})  {site}",aspect="equal")
            ax.set_title(f"({chr(97+i)})  {site}  |  n={len(g):,}", fontsize=7.5)
        cb=fig.add_axes([.89,.27,.018,.47],label="colorbar")
        fig.colorbar(art,cax=cb,label="Samples per hexagon")
        fig.supxlabel("EC sensible heat flux (W m⁻²)",y=.02,fontsize=9)
        fig.supylabel(label+" sensible heat flux (W m⁻²)",x=.015,fontsize=9)
        fig.canvas.draw()
        for ext in ("png","pdf"):
            fig.savefig(d/(name+"."+ext))
        plt.close(fig)

if __name__=="__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Wave 2 screening analyses.")
    parser.add_argument("task", choices=("all", "4", "5", "6"),
                        nargs="?", default="all")
    task = parser.parse_args().task
    tasks = {"4": conformal, "5": pooled, "6": figures}
    for key in tasks if task == "all" else (task,):
        tasks[key]()

