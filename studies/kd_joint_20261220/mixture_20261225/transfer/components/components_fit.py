"""Replay the two WM students, change the deployed view and test gyro pairing."""
from pathlib import Path
from itertools import combinations
from time import perf_counter
from zipfile import ZipFile
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from source_fit import (M,OUT,RUN,CACHE,ARMS,SOURCES,SEEDS,STEPS,inputs,draws,present,
                        fit,ce,teachers,targets,base,torch,pd,np)
from check_plan import read

SAVE=RUN/"components"
VIEWS=("original","center","device")
METHODS=ARMS[:4]+["swap"]


def motion(which):
    t=pd.read_csv(M.parent/"selection/results/MOT"/(which+".csv.gz"))
    ref=read(which).query("ds=='MOT'").reset_index(drop=True)
    pd.testing.assert_frame_equal(t[["person","y"]],ref[["person","y"]])
    a=np.empty((len(t),100,6))
    with ZipFile(M.parents[2]/"data/MotionSense_A_DeviceMotion.zip") as archive:
        for (person,y,trial),r in t.groupby(["person","y","trial"]):
            activity=["dws","ups","wlk","jog","std","sit"][y]
            df=pd.read_csv(archive.open(f"A_DeviceMotion_data/{activity}_{trial}/sub_{person}.csv"))
            a[r.index]=df[[f"{k}.{c}" for k in ("gravity","userAcceleration") for c in "xyz"]].values[
                r.start.values[:,None]+np.arange(100)]
    assert np.isfinite(a).all()
    return a[:,:,:3],a[:,:,3:]


def donors(t,ids,key,seed):
    f=t.iloc[ids].reset_index(drop=True)
    group=f.groupby(["ds","person","y",np.arange(len(ids))//(300*64)]).ngroup().values
    rng=np.random.default_rng([seed,key,20261225])
    dest=np.empty_like(ids)
    for ix in f.groupby(group).indices.values():
        # Group occurrences of the same original, then rotate past the largest multiplicity.
        _,g,n=np.unique(ids[ix],return_inverse=True,return_counts=True)
        order=ix[np.argsort(rng.permutation(len(n))[g],kind="stable")]
        shift=rng.integers(n.max(),len(ix)-n.max()+1)
        dest[order]=np.roll(order,shift)
    np.testing.assert_array_equal(np.sort(dest),np.arange(len(ids)))
    assert (group==group[dest]).all() and (ids!=ids[dest]).all()
    return dest


def run(fold_ids):
    start=perf_counter()
    t,raw,ev,_=inputs(CACHE)
    g,u=motion("train")
    np.testing.assert_array_equal((g+u).astype("float32"),raw[t.ds=="MOT",:,:3])
    keep=t.ds.isin(SOURCES["WM"])
    raw=raw[keep]
    t=t[keep].reset_index(drop=True)
    alt=raw.copy()
    alt[t.ds=="MOT",:,:3]=u
    feats=ce.train.teacher_features(raw)
    SAVE.mkdir(exist_ok=True)
    q=pd.DataFrame(.1,index=SOURCES["WM"],columns=range(5))
    for h in fold_ids:
        folds=[i for i in range(4) if i!=h]
        mask=(t.h!=h).values
        tr=t[mask].reset_index(drop=True)
        assert set(zip(tr.ds,tr.person)).isdisjoint(zip(ev.ds[ev.h==h],ev.person[ev.h==h]))
        tag="".join(map(str,folds))
        key=3000+int(tag)
        models=teachers(tr,feats[mask])
        for seed in SEEDS:
            name=f"WM_{tag}_{seed}.pt"
            path=SAVE/name
            if path.exists():
                continue
            ids,audit=draws(tr,q,key,seed,30,per_epoch=3840)
            stream=present(raw[mask],30,key,seed,True,ids)
            swap=donors(tr,ids,key,seed)
            obj,err=targets(tr,stream,models,swap)
            stats=dict(h=h,seed=seed,err=err,**audit)
            for k in ("P3","P6","swap"):
                stats[k]=np.square(obj[k][0]-obj["LS10"][0]).sum(1).mean()
            rng=np.random.default_rng([key,seed,25])
            ix=np.concatenate([3840*i+rng.permutation(3840)[:1920] for i in range(30)])
            loc=ix[tr.ds.to_numpy()[ids[ix]]=="MOT"]
            stats["mot_changed"]=len(loc)
            replay=seed==SEEDS[0] and h==0
            saved={}
            for view in VIEWS:
                if view=="center":
                    b=stream[3][ix]
                    b=b-b.mean(2,keepdim=True)
                    stream[3][ix]=b/b.square().mean((1,2),keepdim=True).sqrt()
                if view=="device":
                    alt_stream=present(alt[mask],30,key,seed,False,ids)
                    assert torch.equal(stream[4],alt_stream[4])
                    b=alt_stream[3][loc]
                    stream[3][loc]=b/b.square().mean((1,2),keepdim=True).sqrt()
                    del alt_stream
                arms=METHODS if view=="device" else (["P6","swap"] if replay else ["swap"])
                snaps={i:{} for i in (1200,1500,1800)}
                fit(stream,stream[3][:64].cuda(),{k:obj[k] for k in arms},checkpoints=snaps)
                if view!="device" and replay:
                    ref=torch.load((RUN if view=="original" else RUN/"center")/name,weights_only=True)
                    for i,state in snaps.items():
                        for k,w in state.pop("P6").items():
                            torch.testing.assert_close(w,ref[i]["P6"][k],atol=0,rtol=0)
                saved[view]=snaps
            torch.save(saved,path.with_suffix(".tmp"))
            pd.DataFrame([stats]).to_csv(path.with_suffix(".csv"),index=False)
            path.with_suffix(".tmp").replace(path)
            print(name,round(perf_counter()-start,1),stats if replay else "",flush=True)
            del stream,obj


if __name__=="__main__":
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(list(map(int,sys.argv[1:])) or range(4))