"""Fully frozen 6-seed report. Re-read all 48 cells, verify paired indexes, rerun all estimates."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np,pandas as pd
from assess_shared_center import f1
ROOT=Path(__file__).resolve().parent
OLD=ROOT/"shared_center_native_v1";NEW=ROOT/"shared_center_extension_4seed"
SEEDS=(9101,9102,9103,9201,9202,9203)
GROUPS={"first2":SEEDS[:2],"new4":SEEDS[2:],"all6":SEEDS}; NBOOT=20000
TARGETS=("ls","pure3","pure6","soft503","soft506","hard503","hard506")
INPUTS=("s6","sd"); MODES=("pure","soft50","hard50"); DS=("UCI","MOT")
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def raw():
    pairs=[(ds,h,s,(OLD if s in GROUPS["first2"] else NEW)/ds) for ds in DS for h in range(4) for s in SEEDS]
    cells=[(ds,h,s,obj/f"cell_{s}_{h}.npz",obj/f"audit_{s}_{h}.json") for ds,h,s,obj in pairs]
    if not all(p.is_file() and a.is_file() for _,_,_,p,a in cells): raise RuntimeError("No scores before complete 48 cells.")
    previous=pd.read_csv(ROOT/"shared_center_summary_v1/audit.csv").set_index(["dataset","fold","seed"])
    oldc=json.loads((OLD/"contract.json").read_text("utf8")); newc=json.loads((NEW/"contract.json").read_text("utf8"))
    assert newc["original_contract_sha256"]==sha(OLD/"contract.json")
    for k in ("batch","device","files","folds","numpy","steps","torch"):
        assert oldc[k]==newc[k]
    rows=[];targets=[];audits=[];ref={}
    for ds,h,s,path,apath in cells:
        a=json.loads(apath.read_text("utf8")); old=s in GROUPS["first2"]
        assert (a["seed"],a["fold"],a["presentations"])==(s,h,600*96)
        assert a["old_student_logits_bitwise_matched"]==10 and a["old_held_teacher_prob_arrays_bitwise_matched"]==2
        assert max(a["max_delta_match_err"],a["max_delta_dose_err"])<1e-6
        vhash=sha(path)
        if old:assert vhash==previous.loc[(ds,h,s),"output_sha256"]
        audits.append((ds,h,s,old,a["presentations"],10,2,a["max_delta_match_err"],a["max_delta_dose_err"],vhash,sha(apath)))
        for mode,obs in a["targets"].items():targets.append((ds,h,s,mode,obs["mean_correct"],obs["entropy_nats"]))
        with np.load(path,allow_pickle=False) as z:
            y,p,r=(z[k] for k in ("y","person","row"))
            assert len(y)==len(np.unique(r))
            if (ds,h) in ref:
                for xx,base in zip((y,p,r),ref[ds,h]):np.testing.assert_array_equal(xx,base)
            else:ref[ds,h]=[v.copy() for v in (y,p,r)]
            assert set(z.files)==set(["y","person","row"]+[typ+"_"+q for typ in INPUTS for q in TARGETS])
            for typ in INPUTS:
                for q in TARGETS:
                    gg=z[typ+"_"+q];assert gg.shape==(len(y),6) and np.isfinite(gg).all()
                    for who in np.unique(p):
                        ix=p==who;rows.append((ds,h,s,who,typ,q,f1(y[ix],gg[ix])))
    for ds,(n,windows) in {"UCI":(17,5902),"MOT":(24,10709)}.items():
        v=[ref[ds,h] for h in range(4)]
        assert sum(len(r[2]) for r in v)==windows and len(np.unique(np.concatenate([r[2] for r in v])))==windows
        assert sum(len(np.unique(r[1])) for r in v)==n and len(np.unique(np.concatenate([r[1] for r in v])))==n
    F=pd.DataFrame(rows,columns=["dataset","fold","seed","person","input","target","F1"])
    assert len(F)==(17+24)*6*14
    tar=pd.DataFrame(targets,columns=["dataset","fold","seed","target","mass_true","entropy_nats"])
    aud=pd.DataFrame(audits,columns=["dataset","fold","seed","from_first2","presentations","student_arrays_bitwise","teacher_arrays_bitwise","max_delta_match_err","max_delta_dose_err","output_sha256","audit_sha256"])
    return F,tar,aud
def analyze(F):
    summ=[]; byfold=[]; byseed=[]; absolute=[]; persons=[]
    for ds,g in F.groupby("dataset",sort=False):
        p=g.pivot(index=["fold","person","seed"],columns=["input","target"],values="F1")
        t=pd.DataFrame(index=p.index)
        for mode in MODES:
            for typ in INPUTS:t["G_"+typ+"_"+mode]=p[typ,mode+"6"]-p[typ,mode+"3"]
            t["I_"+mode]=t["G_s6_"+mode]-t["G_sd_"+mode]
        t["H_same_dose_soft50_minus_hard50"]=t.I_soft50-t.I_hard50
        t["D_same_midpoint_pure_minus_soft50"]=t.I_pure-t.I_soft50
        t["T_pure_minus_hard50"]=t.I_pure-t.I_hard50
        np.testing.assert_allclose(t.iloc[:,-1],t.iloc[:,-2]+t.iloc[:,-3],atol=1e-10)
        for typ in INPUTS:
            for mode in MODES:
                for j in ("3","6"):
                    t[f"{typ}_{mode}{j}_minus_sameinputLS"]=p[typ,mode+j]-p[typ,"ls"]
        u=t.reset_index();u.insert(0,"dataset",ds);persons.append(u)
        for grp,ss in GROUPS.items():
            tg=t.loc[t.index.get_level_values("seed").isin(ss)]
            ng=tg.groupby(level=["fold","person"]).mean()
            folds=ng.index.get_level_values("fold").to_numpy();n=len(ng);rs=len(ss)
            rng=np.random.default_rng(20261226);w=np.zeros((NBOOT,n))
            for k in range(4):
                ix=np.where(folds==k)[0];w[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=NBOOT)/n
            wseed=rng.multinomial(rs,np.ones(rs)/rs,size=NBOOT)/rs
            for col in ng.columns:
                x=tg[col].unstack("seed")[list(ss)].to_numpy()
                a=np.quantile(w@x.mean(1),[.025,.975])
                both=np.quantile(((w@x)*wseed).sum(1),[.025,.975])
                lfo=[x[folds!=k].mean() for k in range(4)]
                lso=[np.delete(x,k,1).mean() for k in range(rs)]
                summ.append((ds,grp,col,n,rs,x.mean(),*a,*both,(x.mean(1)>0).sum(),(x.mean(0)>0).sum(),min(lfo),max(lfo),min(lso),max(lso)))
            for h,v in tg.groupby(level="fold").mean().iterrows():
                for col,k in v.items():byfold.append((ds,grp,h,col,k))
            for seed,v in tg.groupby(level="seed").mean().iterrows():
                for col,k in v.items():byseed.append((ds,grp,seed,col,k))
            pg=p.loc[p.index.get_level_values("seed").isin(ss)]
            for typ in INPUTS:
                for mode in TARGETS:
                    x=pg[typ,mode].unstack("seed")[list(ss)].to_numpy()
                    a=np.quantile(w@x.mean(1),[.025,.975]);both=np.quantile(((w@x)*wseed).sum(1),[.025,.975])
                    absolute.append((ds,grp,typ,mode,n,rs,x.mean(),*a,*both))
    return (pd.DataFrame(summ,columns=["dataset","group","contrast","participants","seeds","point","lo95_fixedseed","hi95_fixedseed","lo95_person_seed","hi95_person_seed","persons_above0","seeds_above0","lfo_min","lfo_max","lso_min","lso_max"]),
            pd.DataFrame(byfold,columns=["dataset","group","fold","contrast","mean"]),
            pd.DataFrame(byseed,columns=["dataset","group","seed","contrast","mean"]),
            pd.DataFrame(absolute,columns=["dataset","group","input","target","participants","seeds","mean","lo95_fixedseed","hi95_fixedseed","lo95_person_seed","hi95_person_seed"]),
            pd.concat(persons,ignore_index=True))
def main(out):
    if out.exists():raise FileExistsError(out)
    F,t,a=raw();S,bf,bs,A,P=analyze(F)
    # Check first2 previous summary point and fixed-person intervals (original matrix implementation).
    prev=pd.read_csv(ROOT/"shared_center_summary_v1/contrast_summary.csv")
    idx=["dataset","contrast"];prefix=tuple("G_"+x+"_" for x in INPUTS)+("I_","H_","D_","T_")
    prev=prev.loc[prev.contrast.str.startswith(prefix)].set_index(idx).sort_index()
    now=S.loc[(S.group=="first2") & S.contrast.str.startswith(prefix)].set_index(idx).sort_index()
    cols=["point","lo95_fixedseed","hi95_fixedseed"]
    assert prev.index.equals(now.index)
    np.testing.assert_allclose(prev[cols],now[cols],atol=1e-7)
    # Every all6 point must equal the row-weighted mean from the first 2 and last 4.
    temp=S.pivot(index=idx,columns="group",values="point")
    np.testing.assert_allclose(temp["all6"],(2*temp["first2"]+4*temp["new4"])/6,atol=1e-10)
    out.mkdir()
    for fn,D in {"person_seed_F1":F,"target_manipulation":t,"audit":a,"contrast_summary":S,"by_fold":bf,"by_seed":bs,"absolute_F1":A,"person_seed_contrasts":P}.items():D.to_csv(out/(fn+".csv"),index=False,float_format="%.9f")
    main=S.loc[S.contrast.str.startswith(("I_","H_","D_","T_"))]
    print(main[["dataset","group","contrast","point","lo95_fixedseed","hi95_fixedseed","lo95_person_seed","hi95_person_seed","seeds_above0"]].to_string(index=False))
    print("SUCCESS 48 cells 3444 person-seed-arm scores; checked original 16 hashes, 24 original key intervals and all 6-seed mean identities.",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=ROOT/"shared_center_summary_6seed");main(p.parse_args().out)
