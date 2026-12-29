"""Stage 4 paired teachers. Only source training-pool People/labels are accepted."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import hashlib, json, sys, time
from itertools import combinations
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from validation_20261229.teachers import DATA, FOLDS, partition, replay_inputs, Student
from journal_20261226.matched_cnn import matched as hist

AXES = (3,6)
TSTEPS, BATCH = 600, 96
VERSION="cnn-oof-v1"
CACHE=HERE/"runs"/"neural"/"teachers"
EXCLUDE=tuple((j,) for j in FOLDS)+tuple(combinations(FOLDS,2))

def digest(*items):
    d=hashlib.sha256()
    for x in items:
        if isinstance(x,np.ndarray):
            x=np.ascontiguousarray(x); d.update(str((x.dtype.str,x.shape)).encode()); d.update(memoryview(x).cast("B"))
        elif isinstance(x,bytes): d.update(x)
        else: d.update(str(x).encode("utf8"))
        d.update(b"\0")
    return d.hexdigest()

def implementation():
    from inspect import getfile
    source=[Path(__file__),HERE/"NEURAL_STAGE4_PROTOCOL.md",Path(hist.__file__),
            Path(getfile(hist.Student)),Path(getfile(partition))]
    return digest(*(p.read_bytes() for p in source), torch.__version__,np.__version__)

def json_write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2),encoding="utf8")
    tmp.replace(path)

def npz_write(path,**data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".partial.npz"); np.savez_compressed(tmp,**data); tmp.replace(path)

def numeric_people(t,ix):
    return sorted(str(p) for p in t.loc[ix,"person"].unique())

def identity(ds,t,raw,sub,device):
    if ds not in ("KU","MOT"): raise ValueError(ds)
    if len(t)!=len(raw) or len(sub)!=len(t) or raw.shape[1:]!=(100,6) or raw.dtype!=np.float32:
        raise ValueError("expected aligned original 100x6 windows")
    if tuple(np.unique(sub)) != FOLDS or t.groupby("person").fold.nunique().max()!=1:
        raise ValueError("invalid source partition")
    if t.assign(sub=sub).groupby("person").sub.nunique().max()!=1 or set(t.y)!=set(range(6)):
        raise ValueError("source people/classes invalid")
    if not np.array_equal(sub,partition(ds,t)):
        raise ValueError("must use frozen four way subpartition")
    folds=sorted(map(int,t.fold.unique()))
    if len(folds) not in (2,3) or not set(folds).issubset(FOLDS): raise ValueError(folds)
    device=torch.device(device)
    backend=(str(device.type),str(torch.__version__),str(torch.version.cuda) if device.type=="cuda" else "",
             torch.cuda.get_device_name(device) if device.type=="cuda" else str(torch.backends.mkldnn.enabled))
    df=t.to_csv(index=False,lineterminator="\n").encode("utf-8")
    stamp=digest(VERSION,ds,folds,df,raw,sub.astype("int64"),implementation(),backend)
    return dict(ds=ds,folds=folds,device=device.type,backend=list(backend),fingerprint=stamp,
                people=numeric_people(t,np.ones(len(t),bool)),n=len(t),contract=VERSION)

def source_mags(raw):
    return np.column_stack([hist.rms(raw[:,:,s:s+3]) for s in (0,3)]).astype("float32")

def check_mags(m):
    if not np.isfinite(m).all() or m.min()<=0: raise ValueError("nonpositive sensor-block RMS")
    return m

def teacher_seed(ds,folds,excluded):
    idx=int.from_bytes(hashlib.sha256(f"{VERSION}|{ds}|{tuple(folds)}|{tuple(excluded)}".encode()).digest()[:4],"little")
    return 1+idx%2000000000

def pair_fit(t, raw, seed, device="cpu", *, steps=TSTEPS):
    """Fit both nets using common sampled windows, paired rotation/time warp and mask."""
    if steps<2 or not np.array_equal(np.unique(t.y),np.arange(6)): raise ValueError("fit classes/steps")
    device=torch.device(device)
    norm,mag=hist.signals(raw)
    check_mags(mag)
    wp=hist.weights(t).astype("float64")
    logs=np.log(mag).astype("float64")
    mu=np.average(logs,axis=0,weights=wp); sd=np.sqrt(np.average((logs-mu)**2,axis=0,weights=wp))
    if (sd<=1e-12).any(): raise ValueError("zero/undefined source-only RMS deviation")
    z=torch.from_numpy(((logs-mu)/sd).astype("float32"))
    y=torch.from_numpy(t.y.to_numpy(dtype="int64",copy=True)); weights=torch.from_numpy(wp.astype("float32"))
    torch.manual_seed(seed); n3=hist.Net(3)
    torch.manual_seed(seed); n6=hist.Net(6)
    shared=n3.state_dict()
    if not all(torch.equal(v,n6.state_dict()[k]) for k,v in shared.items()): raise AssertionError("paired initialization")
    nets={3:n3.to(device),6:n6.to(device)}
    opts={a:torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01,foreach=False) for a,m in nets.items()}
    rng=np.random.default_rng([239,seed])
    ids=np.concatenate([rng.permutation(len(t)) for _ in range((steps*BATCH+len(t)-1)//len(t))])[:steps*BATCH]
    if len(t)<=len(ids) and np.unique(ids).size!=len(t): raise AssertionError("uncovered fit row")
    torch.manual_seed(seed+1)
    one_mask=torch.ones((BATCH,n3.head.in_features))
    for step,b in enumerate(ids.reshape(steps,BATCH)):
        st=torch.get_rng_state()
        xa=hist.augment(norm[0][b]); after=torch.get_rng_state()
        torch.set_rng_state(st); xg=hist.augment(norm[1][b])
        if not torch.equal(after,torch.get_rng_state()): raise AssertionError("inconsistent paired augmentation")
        mask=F.dropout(one_mask,.15,training=True).to(device)
        x=torch.cat([hist.expanded(u.to(device)) for u in (xa,xg)],1)
        zb=z[b].to(device); w=weights[b].to(device); w=w/w.sum()
        q=(.9*F.one_hot(y[b],6)+.1/6).to(device)
        lr=.003*(.55+.45*np.cos(np.pi*step/(steps-1)))
        for a,model in nets.items():
            opt=opts[a]; opt.param_groups[0]["lr"]=float(lr); opt.zero_grad(set_to_none=True)
            loss=(-(F.log_softmax(model(x,zb,mask),dim=1)*q).sum(1)*w).sum()
            loss.backward(); opt.step()
    blob={"mu":torch.tensor(mu),"sd":torch.tensor(sd),"steps":steps,"seed":seed}
    for a,m in nets.items():
        if m.conv[1].num_batches_tracked.item()!=steps: raise ArithmeticError("teacher count")
        state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
        if not all(torch.isfinite(v).all() for v in state.values()): raise ArithmeticError("nonfinite trained teacher")
        blob["axis"+str(a)]=state
    return blob

def hydrate(blob,device):
    pair={}
    for a in AXES:
        m=hist.Net(a)
        m.load_state_dict(blob["axis"+str(a)],strict=True); pair[a]=m.to(device).eval()
    return pair,blob["mu"].cpu().numpy(),blob["sd"].cpu().numpy()

@torch.inference_mode()
def predict(pair,raw,orig_mags,device):
    """orig_mags are the unaugmented physical window's RMS, not recomputed on an augmented view."""
    models,mu,sd=pair
    check_mags(orig_mags)
    chunks={a:[] for a in AXES}
    for start in range(0,len(raw),512):
        r=raw[start:start+512]; m=orig_mags[start:start+512]
        z=torch.as_tensor((np.log(m).astype("float64")-mu)/sd,dtype=torch.float32,device=device)
        blocks=[]
        for i,s in enumerate((0,3)):
            xx=torch.from_numpy((r[:,:,s:s+3]/m[:,i,None,None]).transpose(0,2,1).copy()).to(device)
            blocks.append(hist.expanded(xx))
        x=torch.cat(blocks,dim=1)
        for a in AXES: chunks[a].append(models[a](x,z).cpu().numpy())
    out={a:np.concatenate(chunks[a]) for a in AXES}
    if any(v.shape!=(len(raw),6) or not np.isfinite(v).all() for v in out.values()): raise ArithmeticError("bad logits")
    return out

def fit_temperature(logits,y,person):
    z=np.asarray(logits,dtype=np.float64); y=np.asarray(y,dtype=int)
    p,inv,n=np.unique(person,return_inverse=True,return_counts=True); w=1/n[inv]; w/=w.sum()
    if z.shape!=(len(y),6) or len(p)<2 or not np.isfinite(z).all(): raise ValueError("temperature OOF population")
    def obj(beta):
        return float(np.sum(w*(logsumexp(z*beta,axis=1)-z[np.arange(len(z)),y]*beta)))
    opt=minimize_scalar(obj,bounds=(.25,4.),method="bounded",options={"xatol":1e-11})
    vals=[1.,.25,4.,float(opt.x)]
    best=min(vals,key=obj)  # input inverse temperature and temperature bounds coincide
    return 1./best,{"n":len(y),"n_people":len(p),"pre_nll":obj(1.),"cal_nll":obj(best)}

def prepare(ds,t,raw,sub,device,out=CACHE):
    """Outer/inner indistinguishable: only source pool, never outer query data, are arguments."""
    meta=identity(ds,t,raw,sub,device)
    root=Path(out)/(ds+"_"+"".join(map(str,meta["folds"]))+"_"+meta["device"]+"_"+meta["fingerprint"][:14])
    root.mkdir(parents=True,exist_ok=True)
    p=root/"source.json"
    if p.is_file():
        if json.loads(p.read_text(encoding="utf8"))!=meta: raise ValueError("source manifest mismatch")
    else: json_write(p,meta)
    final=root/"temperatures.json"
    def blob(ex):
        path=root/("exclude_"+"".join(map(str,ex))+".pt")
        took=~np.isin(sub,ex)
        fit=numeric_people(t,took)
        ban=numeric_people(t,~took)
        if set(fit)&set(ban): raise AssertionError("person leakage")
        key={"fingerprint":meta["fingerprint"],"fit_people":fit,"excluded_people":ban,
             "excluded_subs":list(ex),"seed":teacher_seed(ds,meta["folds"],ex),"steps":TSTEPS}
        if not path.is_file():
            model=pair_fit(t[took].reset_index(drop=True),raw[took],key["seed"],device)
            model["identity"]=key
            tmp=path.with_suffix(".partial.pt"); torch.save(model,tmp); tmp.replace(path)
            print("teacher pair fitted",root.name,ex,flush=True)
        b=torch.load(path,map_location="cpu",weights_only=True)
        if b["identity"]!=key or b["seed"]!=key["seed"] or b["steps"]!=TSTEPS: raise ValueError("model provenance")
        return b
    # No OOF score fold j participates in any model/calibrator that targets j.
    models={}; m0=check_mags(source_mags(raw))
    for j in FOLDS: models[j]=hydrate(blob((j,)),device)
    if final.is_file():
        report=json.loads(final.read_text(encoding="utf8"))
        if report["fingerprint"]!=meta["fingerprint"]: raise ValueError("temperature manifest mismatch")
        with np.load(root/"cal_oof.npz",allow_pickle=False) as cal:
            if report["oof_digest"]!=digest(*(cal[k] for k in sorted(cal.files))): raise ValueError("temperature OOF mismatch")
        for ex in combinations(FOLDS,2): blob(ex)  # validate persisted independent fits
    else:
        arrays={}
        for first,second in combinations(FOLDS,2):
            ex=(first,second); key="".join(map(str,ex))
            pair=hydrate(blob(ex),device)
            for v in ex:
                use=sub==v
                outp=predict(pair,raw[use],m0[use],device)
                for a in AXES: arrays[f"drop{key}_v{v}_a{a}"]=outp[a]
            del pair
        stats={}
        for j in FOLDS:
            held_people=set(numeric_people(t,sub==j)); u=[v for v in FOLDS if v!=j]
            fit_people=set(numeric_people(t,sub!=j))
            if held_people&fit_people: raise AssertionError("calibration leakage")
            yy=np.concatenate([t.y.to_numpy()[sub==v] for v in u])
            people=np.concatenate([t.person.to_numpy()[sub==v] for v in u])
            if set(map(str,np.unique(people)))!=fit_people: raise AssertionError("incomplete temperature people")
            stats[str(j)]={"scored_people":sorted(held_people),"fit_people":sorted(fit_people)}
            for a in AXES:
                zz=np.concatenate([arrays["drop"+"".join(map(str,sorted((j,v))))+f"_v{v}_a{a}"] for v in u])
                temp,info=fit_temperature(zz,yy,people)
                stats[str(j)][str(a)]={"T":temp,**info}
        arrays["source_row"]=np.arange(len(t)); arrays["sub"]=sub; arrays["y"]=t.y.to_numpy()
        npz_write(root/"cal_oof.npz",**arrays)
        report={"fingerprint":meta["fingerprint"],"oof_digest":digest(*(arrays[k] for k in sorted(arrays))),"subfolds":stats}
        json_write(final,report)
    T={j:{a:float(report["subfolds"][str(j)][str(a)]["T"]) for a in AXES} for j in FOLDS}
    if any(not .25<=T[j][a]<=4. for j in FOLDS for a in AXES): raise ArithmeticError("bad temperature")
    return models,T,root

def stream_probabilities(raw,sub,models,T,key,seed,schedule,device,block=8):
    """Rebuild paired views in small blocks; compare all acceleration presentations with students."""
    init,(batches,views,_,_),_=schedule
    batches=batches.cpu(); ids=batches.numpy().ravel()
    mag=check_mags(source_mags(raw))
    torch.manual_seed(101*seed+key); replay=Student("motion",init.head.out_features)
    ones=torch.ones(BATCH,replay.head.in_features)
    arr=torch.from_numpy(raw.transpose(0,2,1).copy()); max_err=0.
    result={a:np.full((len(ids),6),np.nan,dtype="float32") for a in AXES}
    native={a:np.full_like(result[a],np.nan) for a in AXES}
    for lo in range(0,len(batches),block):
        hi=min(len(batches),lo+block); ws=[]; b=batches[lo:hi].numpy().ravel()
        for batch in batches[lo:hi]:
            st=torch.get_rng_state(); aa=hist.augment(arr[batch,:3]); torch.set_rng_state(st)
            gg=hist.augment(arr[batch,3:]); replay.drop(ones)
            ws.append(torch.cat([aa,gg],dim=1))
        wave=torch.cat(ws); zscale=torch.from_numpy(mag[b,0,None,None])
        expected=views[lo:hi].detach().cpu().reshape((-1,3,100))
        err=(wave[:,:3]/zscale-expected).abs().max().item(); max_err=max(max_err,err)
        if err>=2e-5: raise ArithmeticError(f"student and teacher saw different acceleration: {err}")
        wave=wave.transpose(1,2).contiguous().numpy()
        for j in FOLDS:
            take=sub[b]==j
            if not np.any(take): continue
            pos=np.flatnonzero(take)+lo*BATCH
            logits=predict(models[j],wave[take],mag[b[take]],device)
            for a,z in logits.items():
                native[a][pos]=softmax(z.astype("float64")/2.,axis=1)
                result[a][pos]=softmax(z.astype("float64")/(2.*T[j][a]),axis=1)
    for p in (*native.values(),*result.values()):
        if not np.isfinite(p).all() or p.min()<=0: raise ArithmeticError("nonfinite/underflowed native teacher output")
        np.testing.assert_allclose(p.sum(1,dtype=float),1.,atol=2e-7,rtol=0)
    return result,native,max_err
