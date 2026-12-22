"""Vary the teacher under the original synchronized MotionSense streams."""
import json
import sys
from time import perf_counter

from residual import HERE, DEST, ensemble, soften, predict, tensor, setup
from allocation import (FOLDS, SEEDS, VIEWS, inputs, streams, steps, solve, appearances,
                        allocate, ce, np, torch)
from train_pairs import projection, transformed
from measure import panel_data, combine


def run():
    start = perf_counter()
    out = DEST/"MOT"
    out.mkdir(exist_ok=True,parents=True)
    d,x,raw,test,ev,_ = inputs("MOT")
    def normalized(t,a):
        return torch.from_numpy(ce.worker_args(t.assign(**{"eval":False}),a,{})[0])
    signals,evaluation = normalized(d,x),normalized(test,ev)
    for h in FOLDS:
        i,j = d.fold.to_numpy()!=h,test.fold.to_numpy()==h
        t = d[i].reset_index(drop=True)
        ref,query = signals[i],evaluation[j].cuda()
        n = steps("MOT",h)
        models = {}
        with np.load(HERE/"MOT.npz") as f, torch.backends.cudnn.flags(
                enabled=True,deterministic=True,allow_tf32=True):
            check = f[f"train_E{h}"]
            for v in FOLDS:
                if h==v:
                    continue
                pair = tuple(sorted([h,v]))
                models[v] = ensemble(d,pair)
                group = d.fold.isin(pair).to_numpy()
                batch = tensor(raw[group])
                use = (d.fold.to_numpy()[group]==v)
                batch[~use] = 0  # Keep the 512-row chunk shape without other persons' signals.
                p = soften([predict(net,batch) for net in models[v]])
                np.testing.assert_array_equal(p[use],check[t.fold==v])
        for s in SEEDS:
            key = out/f"fold{h}_{s}"
            marker = key.with_suffix(".json")
            if marker.exists():
                assert all(key.with_suffix(ext).exists() for ext in (".npz",".pt",".csv"))
                continue
            schedule = streams(ref,h,s,n,6)
            ids,aug,diff = transformed(raw[i],h,s,schedule)
            present,g,w = appearances(t,ids)
            E = np.full((len(ids),6),np.nan,np.float32)
            with torch.backends.cudnn.flags(enabled=True,deterministic=True,allow_tf32=True):
                for v,part in present.groupby("fold"):
                    six = tensor(aug[part.index])
                    E[part.index] = soften([predict(net,six) for net in models[v]])
            assert E.min()>0 and not torch.backends.cudnn.allow_tf32
            P,err0 = projection(present,E,w)
            q,scales,err = allocate(present,g,w,E,P,h,s)
            with np.load(VIEWS/"MOT"/(key.name+".npz")) as old:
                np.testing.assert_array_equal(ids,old["ids"])
                states,z,seen,audit = solve(ref,t,query,h,s,n,{"oldP":old["q_syncPG"],**q},
                                            h==0 and s==SEEDS[0],presentations=schedule)
                np.testing.assert_array_equal(z["oldP"],old["syncPG"])
                np.testing.assert_array_equal(seen["oldP"],old["train_syncPG"])
            scales.to_csv(key.with_suffix(".csv"),index=False)
            torch.save({a:states[a] for a in q},key.with_suffix(".pt"))
            np.savez(key.with_suffix(".npz"),ids=ids,**{a:z[a] for a in q},
                     **{"train_"+a:seen[a] for a in q},**{"q_"+a:q[a] for a in q})
            rec = dict(panel="MOT",h=h,seed=s,step=n,new=list(q),replayed=True,
                       column_error=max(err0,err),view_error=diff,gpu=torch.cuda.get_device_name(),
                       torch=torch.__version__,cuda=torch.version.cuda,**audit)
            marker.write_text(json.dumps(rec,indent=2)+"\n")
            print(h,s,len(q),round(perf_counter()-start,1),flush=True)


if __name__=="__main__":
    if "measure" in sys.argv:
        import summarize, outcomes
        panel_data("MOT",DEST)
        combine(DEST,["MOT"])
        summarize.allocation(DEST)
        outcomes.summarize(DEST,["MOT"])
    else:
        setup()
        with torch.cuda.stream(torch.cuda.Stream()):
            if "path" in sys.argv:
                sys.path.insert(0,str(HERE.parent/"path"))
                from pin import fit_paths
                fit_paths("MOT",DEST,HERE/"path")
            else:
                run()
        torch.cuda.synchronize()
