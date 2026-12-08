from package_paths import data_root, output_root, SOURCE_DIR
import json
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = output_root() / "wave2" / "02_ablation"
out.mkdir(parents=True, exist_ok=True)
data = data_root()
cache = output_root() / "163_measured_h_qc0_strict_reanalysis"
sources = ["DE-Geb","DE-Kli","US-CRT","US-Ne1","US-Ne2","US-Ne3"]
mead = sources[3:]
target = "H_F_MDS"
direct = "H_direct_unweighted"
residual = "H_residual_unweighted"
fusion = "H_fusion_unweighted"
manifest = json.loads((cache/"measured_h_reanalysis_manifest.json").read_text(encoding="utf8"))
features = manifest["H_features"]
hls = [c for c in features if c.startswith("hr_")]
remove1 = """H_PMOST_iterative USTAR rah_iterative L pmost_available_energy_ratio ustar_ws_ratio
 inv_rah_iterative log_rah_iterative inv_abs_L stable_flag unstable_flag low_turbulence_flag
 ustar_x_tgrad available_energy_x_inv_rah USTAR_roll3_mean USTAR_roll6_mean""".split()
remove2 = """T_rad_K rho epsilon kB_inv HEIGHTC_m z_H_m z_USTAR_m d_m z0m_m z0h_m z_minus_d_m
 TA_K T_rad_minus_TA abs_T_rad_minus_TA available_energy radiation_surplus_lw
 tgrad_available_energy_ratio ws_x_tgrad height_to_measurement_ratio z0h_to_z_ratio
 available_energy_roll3_mean available_energy_roll6_mean
 T_rad_minus_TA_roll3_mean T_rad_minus_TA_roll6_mean
 mod11_lst_day_minus_ta mod11_lst_night_minus_ta
 mod11_lst_day_minus_ta_site_pct mod11_lst_day_minus_ta_site_z
""".split()
assert set(remove1+remove2)<=set(features),set(remove1+remove2)-set(features)
groups={k:[x for x in features if x not in v] for k,v in {"ablation1":remove1,"ablation2":remove1+remove2}.items()}
pd.DataFrame({"feature": features, **{k:[x in v for x in features] for k,v in groups.items()}}).to_csv(out/"features.csv",index=False)
train = pd.read_pickle(cache/"_checkpoint_qc0_oof.pkl").reset_index(drop=True)
ext = pd.read_pickle(cache/"_checkpoint_qc0_external.pkl").reset_index(drop=True)
mead_ref=pd.read_csv(cache/"mead_qc0_group_leaveout_predictions.csv")
key=["site_id","TIMESTAMP_START"]
assert not train.duplicated(key).any()
daily=pd.read_csv(data/"122_external_highres_state_features"/"train_cro6_highres_state_features_daily.csv",usecols=["station","date",*hls])
daily["date"]=pd.to_datetime(daily["date"],errors="coerce").dt.normalize()
daily=daily.dropna(subset=["date"]).drop_duplicates(["station","date"])
daily[hls]=daily[hls].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
raw_hls=train[["site_id","timestamp"]].assign(date=lambda x:pd.to_datetime(x.timestamp).dt.normalize()).merge(daily,left_on=["site_id","date"],right_on=["station","date"],how="left",validate="many_to_one")[hls]
observed=raw_hls.notna()
np.testing.assert_allclose(train[hls].where(observed),raw_hls,atol=1e-12,rtol=1e-12,equal_nan=True)
global_fill={c:train.loc[~observed[c],c].dropna().unique() for c in hls}
assert all(len(x)==1 for x in global_fill.values())
global_fill=pd.Series({c:x[0] for c,x in global_fill.items()})
metrics_rows=[]
fill_rows=[]
all_predictions=[]
def fit(tr,te,columns,seed,use_weight):
    model=LGBMRegressor(objective="regression",n_estimators=240,learning_rate=.045,num_leaves=24,min_child_samples=120,
        subsample=.85,colsample_bytree=.85,reg_lambda=10,random_state=seed,n_jobs=4,verbose=-1,subsample_freq=1)
    model.fit(tr[columns],tr[target],sample_weight=np.ones(len(tr)) if use_weight else None)
    return model.predict(te[columns])
def metrics(y,p):
    e=p-y
    return {'n':len(y),'RMSE':np.sqrt(np.mean(e**2)),'Bias':np.mean(e),'MAE':np.mean(np.abs(e)),'R2':1-np.sum(e**2)/np.sum((y-y.mean())**2)}
def collect(dataset,frame,columns,scope,fold):
    for site,g in frame.groupby("site_id",sort=False):
        if len(g)<2: continue
        for c in columns:
            m=metrics(g[target].to_numpy(),g[c].to_numpy())
            metrics_rows.append(dict(dataset=dataset,fold=fold,site_id=site,model=c,scope=scope,**m))
def run(dataset,fold,tr,te,seed,weight):
    print(dataset,fold,len(tr),len(te),flush=True)
    pred=te[["site_id","timestamp",target,direct,residual,fusion]].copy()
    for name, cols in groups.items():
        pred[name]=fit(tr,te,cols,seed,weight)
    collect(dataset,pred,[direct,residual,fusion,*groups], "all",fold)
    if dataset in ("CRO-6","Mead"):
        med=raw_hls.loc[tr.index].median()
        missing=~observed.loc[te.index]
        changed_cols=~np.isclose(med,global_fill,atol=1e-12,rtol=1e-12,equal_nan=True)
        changed=missing.loc[:,changed_cols].any(axis=1)
        for c,flag in zip(hls,changed_cols):
            fill_rows.append(dict(dataset=dataset,fold=fold,feature=c,archive_global_before_qc=global_fill[c],global_qc0=raw_hls[c].median(),fold_train_qc0=med[c],
                train_observed=int(observed.loc[tr.index,c].sum()),test_missing=int(missing[c].sum()),changed_cells=int(missing[c].sum())*int(flag)))
        if changed.any():
            a,b=tr.copy(),te.copy()
            a[hls]=raw_hls.loc[a.index].fillna(med)
            b[hls]=raw_hls.loc[b.index].fillna(med)
            pred["hls_fold_direct"]=fit(a,b,features,seed,weight)
            pred["hls_fold_mixed_fusion"]=.35*pred[residual]+.65*pred["hls_fold_direct"]
        else:
            pred["hls_fold_direct"]=pred[direct]
            pred["hls_fold_mixed_fusion"]=pred[fusion]
        pred["hls_changed_input"]=changed
        cs=[direct,fusion,"hls_fold_direct","hls_fold_mixed_fusion"]
        collect(dataset,pred,cs,"all_hls",fold)
        collect(dataset,pred.loc[changed],cs,"hls_affected",fold)
    pred["dataset"]=dataset
    all_predictions.append(pred)
    pd.DataFrame(metrics_rows).to_csv(out/"metrics_progress.csv",index=False)
    pd.DataFrame(fill_rows).to_csv(out/"hls_medians.csv",index=False)

for i,s in enumerate(sources):
    run("CRO-6",s,train.loc[train.site_id.ne(s)],train.loc[train.site_id.eq(s)],20262201+i,True)
m=train.loc[train.site_id.isin(mead)].drop(columns=[direct,residual,fusion]).merge(mead_ref[key+[direct,residual,fusion]],on=key,validate="one_to_one")
m.index=train.index[train.site_id.isin(mead)]
run("Mead","three_sites",train.loc[~train.site_id.isin(mead)],m,20265311,True)
run("ICOS","three_sites",train,ext,20261011,False)
p=pd.concat(all_predictions,ignore_index=True)
p.to_csv(out/"predictions.csv.gz",index=False)
sites=pd.DataFrame(metrics_rows)
baseline=sites.query("model == @direct")[["dataset","site_id","scope","RMSE","Bias","MAE","R2"]]
site=sites.merge(baseline,on=["dataset","site_id","scope"],suffixes=("","_archive_direct"))
for c in ["RMSE","Bias","MAE","R2"]:
    site["delta_"+c]=site[c]-site[c+"_archive_direct"]
site.to_csv(out/"site_metrics.csv",index=False)
macro=site.groupby(["dataset","scope","model"],sort=False).agg({"n":"sum",**{c:"mean" for c in ["RMSE","Bias","MAE","R2","delta_RMSE","delta_Bias","delta_MAE","delta_R2"]}}).reset_index()
macro.to_csv(out/"macro_metrics.csv",index=False)
fig,axs=plt.subplots(1,2,figsize=(11,4),layout="constrained")
for i,name in enumerate(groups):
    g=site.query("scope=='all' and model==@name")
    axs[0].scatter(g.delta_RMSE,np.arange(len(g))+i*.2,label=name,s=18)
axs[0].set_yticks(np.arange(len(g)),(g.dataset+" "+g.site_id).tolist(),fontsize=7)
axs[0].axvline(0,color="gray",lw=.8)
axs[0].set_xlabel("Change in RMSE vs archived direct (W m$^{-2}$)")
axs[0].legend(frameon=False)
g=site.query("scope=='hls_affected' and model=='hls_fold_direct'")
axs[1].barh((g.dataset+" "+g.site_id).tolist(),g.delta_RMSE,color="#31748b")
axs[1].set_xlabel("Affected rows: fold fill vs archive (W m$^{-2}$)")
fig.savefig(out/"ablation_and_hls.png",dpi=300)
print(macro.to_string(index=False),flush=True)



