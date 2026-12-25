"""Paired location and sign convention check. No fitting or model selection."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MIX = HERE.parent
sys.path.insert(0, str(MIX))
from mix_score import PAIRS, ARMS

CASES = ["equal","walk80"]
SITES = ["back","thigh","back_flip","thigh_flip"]
SOURCE = MIX.parents[2]/"data/HARTH.zip"


def windows(archive):
    frames, signals = [], []
    fields = ["back_x","back_y","back_z","thigh_x","thigh_y","thigh_z"]
    labels = {1:0,2:1,7:2,6:3,4:4,5:4}
    with ZipFile(SOURCE) as raw:
        for name in sorted(raw.namelist()):
            subject = Path(name).stem
            if not (subject.startswith("S") and name.lower().endswith(".csv")):
                continue
            df = pd.read_csv(raw.open(name), usecols=["timestamp","label"]+fields)
            times = pd.to_datetime(df.timestamp,format="mixed").to_numpy(dtype="datetime64[ns]").astype(np.int64)
            dt = np.diff(times)
            factor = round(20000000/np.median(dt))
            assert factor in (1,2)
            n = factor*100
            y = df.label.to_numpy()
            xy = df[fields].to_numpy(dtype=np.float32)
            boundary = (y[:-1]!=y[1:]) | (abs(dt-20000000//factor)>1000000)
            edges = np.r_[0,1+np.flatnonzero(boundary),len(df)]
            starts = np.concatenate([np.arange(i,j-n+1,n) for i,j in zip(edges,edges[1:]) if y[i] in labels])
            ix = starts[:,None]+np.arange(n)
            assert (y[ix]==y[starts,None]).all()
            x = xy[ix].reshape(-1,100,factor,6).mean(2)
            assert np.isfinite(x).all() and (np.diff(starts)>=n).all()
            frames.append(pd.DataFrame(dict(person=subject,row=starts,original=y[starts])))
            signals.append(x)
    table = pd.concat(frames,ignore_index=True)
    table["action"] = table.original.map(labels)
    pd.testing.assert_frame_equal(table,pd.read_csv(BytesIO(archive.read("review/inputs/HARTH.csv.gz")),compression="gzip"))
    assert len(table)==49027 and table.person.nunique()==22
    print("Matched HARTH indices",len(table))
    return table,np.concatenate(signals)


def auc(a,b):
    # Ranking is invariant to any per-class constant logit offsets.
    b = np.sort(b)
    return 50*(np.searchsorted(b,a,"left")+np.searchsorted(b,a,"right")).mean()/len(b)


def predict(archive):
    import torch
    sys.path.insert(0,str(MIX.parent/"base_ce"))
    from model import Student
    table,x = windows(archive)
    groups = {who:part.groupby("action").groups for who,part in table.groupby("person")
              if part.action.nunique()==5}
    assert len(groups)==17 and auc([0,1,2],[1])==50
    motion = []
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = Student("motion",5).to(device).eval()
    sensors = torch.tensor(x.reshape(-1,100,2,3),device=device).permute(2,0,3,1).contiguous()
    scale = sensors.square().mean((2,3),keepdim=True).sqrt()
    assert (scale>0).all()
    sensors /= scale
    # Both alignments are fixed from UCI's sensor descriptions. No choice by target scores.
    sign = sensors.new_tensor([1,-1,-1]).view(1,1,3,1)
    batch = torch.cat((sensors,sensors*sign)).flatten(0,1)
    diffs,outputs = [],{}
    with torch.inference_mode():
        for h,s in PAIRS:
            stem = f"f{h}_{s}"
            states = torch.load(MIX/"runs"/(stem+".pt"),map_location="cpu",weights_only=True)
            with np.load(BytesIO(archive.read("review/outputs/"+stem+".npz"))) as votes, \
                 np.load(BytesIO(archive.read("margin_full/"+stem+".npz"))) as ref:
                for arm in ARMS:
                    for case in CASES:
                        key = case+"_"+arm
                        net.load_state_dict(states[key])
                        z = torch.cat([net(b) for b in batch.split(4096)]).cpu().numpy().reshape(4,len(table),5)
                        assert np.isfinite(z).all()
                        v = 1+z[:,:,1:].argmax(2)
                        g = z[:,:,0].astype(float)-np.take_along_axis(z,v[:,:,None],axis=2)[:,:,0]
                        outputs[stem+"_"+key] = (v+5*(g>=0)).astype("uint8")
                        for j,site in enumerate(SITES):
                            logits = z[j].astype(float)
                            for who,ix in groups.items():
                                run = np.asarray(ix[1])
                                rival = v[j,run]
                                top = np.where(g[j,run]>=0,0,rival)
                                ranks = []
                                for a,b in ((1,4),(0,4),(1,0)):
                                    pos,neg = np.asarray(ix[a]),np.asarray(ix[b])
                                    ranks.append(auc(logits[pos,a]-logits[pos,b],logits[neg,a]-logits[neg,b]))
                                motion.append([h,s,arm,case,site,who,min(map(len,ix.values())),
                                    100*(rival==1).mean(),100*(rival==4).mean(),
                                    100*(top==1).mean(),100*(top==4).mean(),100*(top==0).mean(),*ranks])
                        for j,site in enumerate(SITES[:2]):
                            p = site+"_"+key
                            rg,rv = ref[p+"_g"],ref[p+"_v"]
                            diffs.append([h,s,site,key,len(table),np.sum(v[j]!=rv),np.sum((g[j]>=0)!=(rg>=0)),
                                          np.sum(z[j].argmax(1)!=np.where(rg>=0,0,rv)),abs(g[j]-rg).max()])
                        if case=="equal":
                            diffs.append([h,s,"back_flip",key,len(table),None,None,
                                          np.sum(z[2].argmax(1)!=votes["back_rot_"+key]),None])
            print(stem,flush=True)
    audit = pd.DataFrame(diffs,columns="h seed site model n rival_diff gate_diff prediction_diff max_margin_diff".split())
    print(audit.groupby("site")[["n","rival_diff","gate_diff","prediction_diff"]].sum(),audit.max_margin_diff.max())
    audit.to_csv(HERE/"replay.csv",index=False)
    fields = "h seed arm case site person min_class_windows rival_run rival_stairs correct_run to_stairs to_walk auc_rs auc_ws auc_rw"
    motion = pd.DataFrame(motion,columns=fields.split())
    assert motion.filter(like="auc_").apply(lambda x:x.between(0,100)).all().all()
    motion.to_csv(HERE/"motion.csv.gz",index=False,float_format="%.10g")
    np.savez_compressed(HERE/"gates.npz",**outputs)


if __name__=="__main__":
    with ZipFile(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/"Downloads/HAR_Mixture_Audit_addce464.zip") as archive:
        predict(archive)
