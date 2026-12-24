"""Same 600 presentations, two passes. No checkpoint choice on held-out users."""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
X = HERE.parent
sys.path.insert(0,str(X))
import train_cross as tc
from train_cross import torch, base, ce, M, G, SEEDS, DS, FOLDS, total

ARMS = ("RR","SS","RS","SR","Mix","MM","MS","SM","LS10")
POINTS = list(range(150,1201,150))


def labels(t, ids, e, owner, order):
    q,_,_,s,_ = tc.cross(t,ids,e,owner,None)
    w = ce.weights(t.person.values,t.y.values,e.shape[1])[ids]
    w = (w/w.sum(1,keepdims=True)).ravel()
    fr = t.iloc[ids.ravel()].reset_index(drop=True)
    g = fr.groupby(["person","y"]).ngroup().to_numpy()
    def avg(a):
        return total(a,g,w)/np.bincount(g,w)[:,None]
    mean = avg(s)
    r = q["Residual"]
    z = dict(S=s.astype("float32"),R=r,M=mean[g].astype("float32"))
    z["X"] = (z["S"]+r)/2
    err = max(abs(avg(a)-mean).max() for a in z.values())
    assert err<1e-7
    z["L"] = (.9*np.eye(e.shape[1])[fr.y.values]+.1/e.shape[1]).astype("float32")
    later = (96*order[600:,None]+np.arange(96)).ravel()
    out = {}
    for name in ARMS:
        a,b = {"Mix":"XX","LS10":"LL"}.get(name,name)
        out[name] = np.concatenate([z[a],z[b][later]])
    undo = np.argsort(later)
    def cumulative(name):
        v = out[name]
        return v[:len(s)]+v[len(s):][undo]
    for a,b in (("RS","SR"),("RS","Mix"),("SM","MS")):
        np.testing.assert_array_equal(cumulative(a),cumulative(b))
    return out,err


def run(ds):
    start = perf_counter()
    parts = pd.read_csv(M/"folds.csv")
    plan = pd.read_csv(M/"steps.csv").set_index(["ds","h"])
    d,raw,x,ev,test = tc.data(ds)
    pd.testing.assert_frame_equal(tc.partition(ds,d,ev),parts[parts.ds==ds].reset_index(drop=True))
    models = tc.teachers(d,raw)
    features = ce.train.teacher_features(raw)[:,:32]
    log, outputs = [],{}
    points = sorted(POINTS+([350,400] if ds=="MOT" else []))
    with np.load(M/f"{ds}.npz") as ls, np.load(G/f"{ds}.npz") as group, np.load(X/f"{ds}.npz") as orig, np.load(X/f"bridge_{ds}.npz") as bridge:
        for h in FOLDS:
            keep,held = (d.fold!=h).to_numpy(),(ev.fold==h).to_numpy()
            train, query = x[keep],test[held].cuda()
            clean = train.cuda()
            t = d[keep].reset_index(drop=True)
            assert set(t.person).isdisjoint(ev.person[held])
            pool = {v:models[h,v] for v in FOLDS if v!=h}
            owner = tc.groups(t,features[keep],DS.index(ds))["Signal"]
            ty,vy = t.y.values,ev.y.values[held]
            tw = ce.weights(t.person.values,ty,t.y.nunique())
            fixed = 600 if ds=="AICOS" else base.steps(ds,h)
            chosen = int(plan.loc[(ds,h),"steps"])
            for seed in SEEDS:
                key = f"fold{h}_{seed}_"
                sched = tc.streams(train,h,seed,600,t.y.nunique())
                ids = sched[1][0].cpu().numpy()
                e = tc.supervise(t,raw[keep],pool,h,seed,sched)
                sched,order = tc.extend(sched,1200,h,seed)
                q,err = labels(t,ids,e,owner,order)
                seen = {}
                def observe(name,net,n):
                    if n<=600 and name in ("RS","SR","MS","SM"):
                        if n==600:
                            np.testing.assert_array_equal(base.predict(net,query),seen[name[0]*2])
                        return
                    a = base.predict(net,clean)
                    z = base.predict(net,query)
                    if n==600:
                        seen[name] = z
                    checked = False
                    if n in (fixed,chosen) and name in ("LS10","SS","RR"):
                        tag = {"SS":"Signal","RR":"Residual"}.get(name,name)
                        if n!=chosen:
                            ref = bridge[key+tag]
                        elif name=="LS10":
                            ref = ls[key+tag]
                        elif name=="RR":
                            ref = orig[key+tag]
                        else:
                            ref = group[key+"SignalFull" if key+"SignalFull" in group else key+"Signal"]
                        if n>=600 or name=="LS10":
                            np.testing.assert_array_equal(z,ref)
                            checked = True
                    def nll(v,y):
                        return np.logaddexp.reduce(v.astype(float),axis=1)-v[np.arange(len(y)),y]
                    log.append(dict(ds=ds,h=h,seed=seed,arm=name,step=n,err=err,checked=checked,
                                    train_nll=np.average(nll(a,ty),weights=tw),
                                    train_acc=100*np.average(a.argmax(1)==ty,weights=tw)))
                    outputs[key+name+"_"+str(n)] = z.argmax(1).astype("uint8")
                    outputs[key+name+"_"+str(n)+"_nll"] = nll(z,vy).astype("float32")
                observers = {n:lambda label,net,n=n:observe(label,net,n) for n in points}
                _,last,_,_ = tc.solve(train,t,query,h,seed,1200,q,presentations=sched,
                                       criterion=base.soft_ce,observers=observers)
                for name,z in last.items():
                    np.testing.assert_array_equal(z.argmax(1),outputs[key+name+"_1200"])
                print(ds,h,seed,round(perf_counter()-start,1),flush=True)
    assert len(outputs)==2*len(log)
    np.savez_compressed(HERE/f"{ds}.npz",**outputs)
    pd.DataFrame(log).to_csv(HERE/f"{ds}_train.csv",index=False)


if __name__=="__main__":
    base.setup()
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in sys.argv[1:] or ("MOT","AICOS","KU","WISDM"):
            run(ds)
    torch.cuda.synchronize()
