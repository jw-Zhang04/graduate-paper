"""Independent score aggregation. Refuses to score anything until all 16 frozen cells pass."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np, pandas as pd
HERE=Path(__file__).resolve().parent
TOP=HERE/"shared_center_native_v1"
DS=("UCI","MOT"); SEEDS=(9101,9102); K=6; NBOOT=20000
def f1(y,z):
    cm=np.bincount(K*y+z.argmax(1),minlength=K*K).reshape(K,K)
    assert (cm.sum(1)>0).all()
    return np.mean(200*cm.diagonal()/(cm.sum(0)+cm.sum(1)))
def go(out):
    if out.exists(): raise FileExistsError(out)
    cells=[(ds,h,s,TOP/ds/f"cell_{s}_{h}.npz",TOP/ds/f"audit_{s}_{h}.json") for ds in DS for h in range(4) for s in SEEDS]
    if not all(p.is_file() and a.is_file() for _,_,_,p,a in cells): raise RuntimeError("No partial result; wait for all 16 cells.")
    rows=[];audit=[]; target=[]; refrows={}
    scores=["ls","pure3","pure6","soft503","soft506","hard503","hard506"]
    for ds,h,s,path,apath in cells:
        a=json.loads(apath.read_text(encoding="utf8"))
        assert a["old_student_logits_bitwise_matched"]==10 and a["old_held_teacher_prob_arrays_bitwise_matched"]==2
        assert max(a["max_delta_match_err"],a["max_delta_dose_err"])<1e-6
        audit.append((ds,h,s,a["presentations"],a["old_student_logits_bitwise_matched"],a["old_held_teacher_prob_arrays_bitwise_matched"],a["max_delta_match_err"],a["max_delta_dose_err"],hashlib.sha256(path.read_bytes()).hexdigest()))
        for mode,dd in a["targets"].items(): target.append((ds,h,s,mode,dd["mean_correct"],dd["entropy_nats"]))
        with np.load(path,allow_pickle=False) as z:
            y,p,r=(z[k] for k in ("y","person","row"))
            assert len(y)==len(np.unique(r)) and np.isin(y,np.arange(6)).all()
            if (ds,h) in refrows:
                for x,y0 in zip((y,p,r),refrows[ds,h]): np.testing.assert_array_equal(x,y0)
            else: refrows[ds,h]=[x.copy() for x in (y,p,r)]
            assert set(z.files)==set(["y","person","row"]+[typ+"_"+m for typ in ("s6","sd") for m in scores])
            for typ in ("s6","sd"):
                for m in scores:
                    logits=z[typ+"_"+m]
                    assert np.isfinite(logits).all()
                    for who in np.unique(p): rows.append((ds,h,s,who,typ,m,f1(y[p==who],logits[p==who])))
    F=pd.DataFrame(rows,columns=["dataset","fold","seed","person","input","target","F1"])
    expected={"UCI":(17,5902),"MOT":(24,10709)}
    for ds,(n,windows) in expected.items():
        v=[refrows[ds,h] for h in range(4)]; assert sum(len(r[2]) for r in v)==windows and len(np.unique(np.concatenate([r[2] for r in v])))==windows
        assert sum(len(np.unique(r[1])) for r in v)==len(np.unique(np.concatenate([r[1] for r in v])))==n
    assert len(F)==(17+24)*2*14
    allinter=[]; summaries=[]; perf=[]; byfold=[]; byseed=[]; allprof=[]
    for ds,g in F.groupby("dataset",sort=False):
        p=g.pivot(index=["fold","person","seed"],columns=["input","target"],values="F1")
        iv=pd.DataFrame(index=p.index)
        def add(label,vals): iv[label]=vals
        for c in ("pure","soft50","hard50"):
            for typ in ("s6","sd"):
                add("G_"+typ+"_"+c,p[typ,c+"6"]-p[typ,c+"3"])
            add("I_"+c,iv["G_s6_"+c]-iv["G_sd_"+c])
        add("H_same_dose_soft50_minus_hard50",iv.I_soft50-iv.I_hard50)
        add("D_same_midpoint_pure_minus_soft50",iv.I_pure-iv.I_soft50)
        add("T_pure_minus_hard50",iv.I_pure-iv.I_hard50)
        np.testing.assert_allclose(iv.iloc[:,-1],iv.iloc[:,-2]+iv.iloc[:,-3],atol=1e-10)
        for k in ("s6","sd"):
            for c in ("pure","soft50","hard50"):
                for j in ("3","6"):
                    add(k+"_"+c+j+"_minus同输入LS",p[k,c+j]-p[k,"ls"])
        mm=iv.groupby(level=["fold","person"]).mean()
        fold=mm.index.get_level_values("fold").to_numpy()
        n=len(mm); rng=np.random.default_rng(20261226); w=np.zeros((NBOOT,n))
        for h in range(4):
            ix=np.where(fold==h)[0]
            w[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=NBOOT)/n
        point=mm.mean().values
        ci=np.quantile(w@mm.to_numpy(),[.025,.975],axis=0)
        fold_m=iv.groupby(level="fold").mean();seed_m=iv.groupby(level="seed").mean()
        for i,col in enumerate(mm.columns):
            v=mm[col].values
            summaries.append((ds,col,n,point[i],ci[0,i],ci[1,i],int((v>0).sum()),int((v>1).sum()),int((v< -1).sum()),int((fold_m[col]>0).sum()),int((seed_m[col]>0).sum())))
        for label,df in [("seed",seed_m),("fold",fold_m)]:
            outtab=byfold if label=="fold" else byseed
            for key, vals in df.iterrows():
                for col,vv in vals.items():outtab.append((ds,key,col,vv))
        iv_reset=iv.reset_index();iv_reset.insert(0,"dataset",ds);allinter.append(iv_reset)
        av=p.groupby(level=["fold","person"]).mean()
        lowhi=np.quantile(w@av.to_numpy(),[.025,.975],axis=0)
        for i,(typ,c) in enumerate(av.columns):perf.append((ds,typ,c,n,av[typ,c].mean(),lowhi[0,i],lowhi[1,i]))
    F=F.sort_values(["dataset","fold","seed","person","input","target"])
    out.mkdir()
    def save(name,items,cols):
        pd.DataFrame(items,columns=cols).to_csv(out/(name+".csv"),index=False,float_format="%.9f")
    F.to_csv(out/"person_seed_F1.csv",index=False,float_format="%.9f")
    pd.concat(allinter,ignore_index=True).to_csv(out/"person_seed_contrasts.csv",index=False,float_format="%.9f")
    save("contrast_summary",summaries,["dataset","contrast","participants","point","lo95_fixedseed","hi95_fixedseed","persons_above0","persons_above1","persons_below_minus1","fold_means_above0","seed_means_above0"])
    save("absolute_F1",perf,["dataset","input","target","participants","mean","lo95_fixedseed","hi95_fixedseed"])
    save("by_fold",byfold,["dataset","fold","contrast","mean"])
    save("by_seed",byseed,["dataset","seed","contrast","mean"])
    save("audit",audit,["dataset","fold","seed","presentations","student_arrays_bitwise","teacher_arrays_bitwise","max_delta_match_err","max_delta_dose_err","output_sha256"])
    save("target_manipulation",target,["dataset","fold","seed","target","avg_true_class_mass","entropy_nats"])
    print("success",len(audit),"cells",len(F),"scores")
    display=pd.read_csv(out/"contrast_summary.csv")
    print(display.loc[display.contrast.str.startswith(("I_","H_","D_","T_"))].to_string(index=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default=HERE/"shared_center_summary_v1",type=Path);go(p.parse_args().out)
