"""Paired reruns with WM draws, original inputs, source-only model selection."""
from pathlib import Path
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
U=HERE.parent
MECH=U.parents[1]/"mechanism_20261222"
G=MECH/"projection/boundary/matched/groups/crossed"
sys.path.insert(0,str(U))
from source_fit import (CACHE, RUN, SEEDS, SOURCES, inputs, teachers, ce, draws,
                        present, fit, np, pd, torch, base)
sys.path[:0]=[str(G/"difficulty"),str(MECH/"full_strength")]
from fit_d import tc, controls
from legal import sample, projection, random
from strength.support import targets, margins
from allocation import total

SAVE=RUN/"replication"

def ownership(t,features):
    # Keep the signal partition inside the original source, teacher and common action.
    own=np.empty(len(t),int)
    for ds,ix in t.groupby("ds").indices.items():
        part=t.iloc[ix].reset_index(drop=True)
        own[ix]=tc.groups(part,features[ix,:32],tc.DS.index(ds))["Signal"]
    return own


def allocation(t,ids,e,own):
    arms={k:[] for k in ("R","S","RD","SD","P6")}
    logs=[]
    for start in range(0,len(ids),300*64):
        sl=slice(start,start+300*64)
        w=np.full(300*64,1/64)
        orig,info,p,*_=tc.cross(t,ids[sl],e[sl],own,None,w)
        clean,checks=controls(t,ids[sl],orig,w)
        arms["P6"].append(p)
        for k,src in (("R","Residual"),("S","Shrink")):
            arms[k].append(orig[src])
            arms[k+"D"].append(clean[k+"D"])
        for row in checks:
            logs.append(dict(end=start//64+300,alpha=info["alpha"],err=info["err"],**row))
    return {a:np.concatenate(v).astype("float32") for a,v in arms.items()},logs


def exchange(f,e,key,seed):
    g=f.groupby(["person","y"]).ngroup().to_numpy()
    n=np.bincount(g)
    assert set(n)=={320,640}
    w=1/n[g]
    e=e.astype(float)
    p,_=projection(f,e,w)
    who,shared,offset=margins(f,g,w,e,p,None)
    make,_,b=targets(f,g,w,e,p,None)
    assert np.array_equal(who.index,np.arange(len(who)))
    rng=random.Random(key*100000+seed)
    maps=np.zeros((3,len(who)),int)
    k=5
    for ix in who.groupby(who).indices.values():
        a=shared.reshape(-1,k,k)[ix]
        shift=b.reshape(-1,k,k)[ix]
        legal=((a[:,None]+shift[None]>0)|np.eye(k,dtype=bool)).all((2,3))
        assert legal.diagonal().all()
        maps[:,ix]=ix[sample(legal,rng,3)[0]]
    q={"P":p,"E":e}
    rows=[]
    ref=np.arange(len(who))
    for j,donor in enumerate(maps):
        name=f"F{j}"
        v=make(donor)
        keep=(donor==ref)[f.person.to_numpy()]
        v[keep]=e[keep]
        err=abs(total(v-p,g,w)-b[donor].reshape(-1,k)).max()
        assert err<2e-7
        q[name]=v
        rows.append(dict(arm=name,moved=(donor!=ref).sum(),error=err,
                         distance=((b-b[donor])**2).sum()/(2*(b*b).sum()),
                         donor=" ".join(map(str,donor))))
    one=np.eye(k)[f.y.values]
    return {a:((one+v)*.5).astype("float32") for a,v in q.items()},g,rows


def run(folds):
    start=perf_counter()
    tab,raw,ev,_=inputs(CACHE)
    steps=pd.read_csv(U/"steps.csv").query("policy=='WM' and arm=='LS10'").set_index("outer").selected
    SAVE.mkdir(exist_ok=True)
    for h in folds:
        tag="".join(str(i) for i in range(4) if i!=h)
        key=3000+int(tag)
        use=(tab.ds.isin(SOURCES["WM"]) & (tab.h!=h)).values
        tr=tab[use].reset_index(drop=True)
        assert set(zip(tr.ds,tr.person)).isdisjoint(zip(ev.ds[ev.h==h],ev.person[ev.h==h]))
        wave=raw[use]
        feats=ce.train.teacher_features(wave)
        pool=teachers(tr,feats,only_six=True)
        t=pd.DataFrame(dict(ds=tr.ds,fold=tr.groupby(["ds","h"]).ngroup(),
                            person=tr.groupby(["ds","person"]).ngroup(),y=tr.action))
        own=ownership(t,feats)
        for seed in SEEDS:
            path=SAVE/f"WM_{tag}_{seed}.pt"
            if path.exists():
                continue
            ids,audit=draws(tr,pd.DataFrame(.1,index=SOURCES["WM"],columns=range(5)),key,seed,30,per_epoch=3840)
            assert audit["quota_err"]==0
            stream=present(wave,30,key,seed,True,ids)
            x=np.concatenate([ce.train.teacher_features(a) for a in np.array_split(stream[-1],32)])
            ix=tr.iloc[ids].groupby(["ds","h"]).indices
            e=np.full((len(ids),5),np.nan,dtype="float32")
            for (ds,v),ii in ix.items():
                e[ii]=ce.train.soften(pool[ds,v,6].predict_proba(x[ii]).astype("float32"))
            q,logs=allocation(t,ids,e,own)
            paired,g,exchange_log=exchange(t.iloc[ids].reset_index(drop=True),e,key,seed)
            q.update(paired)
            replay=seed==SEEDS[0]
            if not replay:
                q.pop("P6")
            snaps={int(steps[h]):{},1800:{}}
            seen={}
            w=np.full(len(ids),1/64)
            fit(stream,stream[3][:64].cuda(),{k:(v,w) for k,v in q.items()},
                verify=replay,checkpoints=snaps,seen=seen)
            if replay:
                orig=torch.load(RUN/path.name,weights_only=True)
                for i in snaps:
                    for k,v in snaps[i].pop("P6").items():
                        torch.testing.assert_close(v,orig[i]["P6"][k],atol=0,rtol=0)
            for name in paired:
                snaps[steps[h]].pop(name)
            for row in [dict(arm="E",moved=0,error=0,distance=0,donor=""),*exchange_log]:
                name=row["arm"]
                delta=q[name].astype(float)-q["P"]
                b=total(delta,g,1/np.bincount(g)[g])[g]
                row["B"]=np.mean((b*(seen[name]-seen["P"])).sum(1))
                row["mass"]=np.mean((b*b).sum(1))
                if name=="E":
                    exchange_log.append(row)
            assert np.ptp([a["mass"] for a in exchange_log])<1e-8
            pd.DataFrame(logs).assign(outer=h,seed=seed).to_csv(path.with_suffix(".csv"),index=False)
            pd.DataFrame(exchange_log).assign(outer=h,seed=seed).to_csv(path.with_suffix(".exchange.csv"),index=False)
            torch.save(snaps,path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            print(h,seed,round(perf_counter()-start,1),flush=True)
            del stream,seen,q,paired,x


if __name__=="__main__":
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(list(map(int,sys.argv[1:])) or range(4))
