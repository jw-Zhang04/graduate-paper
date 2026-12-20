"""Independent checks of the offset identity, trained losses and person-level classification."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from subject_targets import project
from fit_projected import OUT, SETS, FIRST, REAL, PAM, target_path
import torch
from torch.nn.functional import cross_entropy, log_softmax

torch.set_num_threads(1)


def loss(z,q,y):
    return .5*cross_entropy(z,y)-2*(q*log_softmax(z/2,1)).sum(1).mean()


def example():
    x = np.array([[.60,.35,.05],[.60,.25,.15],[.60,.05,.35],[.60,.15,.25]])
    y = np.zeros(4,dtype=int)
    u = np.array([1,1,2,2])
    p = project(x,y,u)
    a = .4*np.sqrt(4.2)/(1+np.sqrt(4.2))
    np.testing.assert_allclose(p[:,1],[a,.4-a,.4-a,a],atol=1e-11,rtol=0)
    np.testing.assert_allclose(project(p,y,u),p,atol=1e-11,rtol=0)
    binary = np.array([[.6,.4],[.55,.45],[.7,.3],[.3,.7]])
    np.testing.assert_allclose(project(binary,y,u),binary)
    q = torch.tensor(x)
    h = q.mean(0).expand_as(q)
    b = (q-h).reshape(2,2,3).mean(1).repeat_interleave(2,0)
    z = torch.arange(q.numel(),dtype=torch.float64).reshape_as(q)/10
    y = torch.tensor(y,dtype=torch.long)
    def change(target):
        return loss(z+b,target,y)-loss(z+b,h,y)-loss(z,target,y)+loss(z,h,y)
    assert abs(change(torch.tensor(p)))<1e-11
    torch.testing.assert_close(change(q),-b.square().sum(1).mean(),rtol=0,atol=1e-12)


def verify():
    obj = pd.read_csv(OUT/"objectives.csv").set_index(["dataset","teacher","h","seed","student"])
    scores = pd.read_csv(OUT/"scores.csv.gz",dtype={"endpoint":str})
    f1 = scores.query("arm=='P' and endpoint=='30'").set_index(["dataset","teacher","person","seed"]).F1
    err_loss,err_f1 = [],[]
    negative_rows = total_rows = 0
    for ds in SETS:
        root = {"PAMAP2":PAM/"results","REALDISP":REAL}.get(ds,FIRST/"results"/ds)
        index = pd.read_csv(root/"index.csv")
        dev,test = (index[~index["eval"]],index[index["eval"]]) if "eval" in index else (index,index)
        for t in ("tree","deep") if ds!="PAMAP2" else ("tree",):
            with np.load(OUT/ds/t/"predictions.npz") as a, np.load(target_path(ds,t)) as targets:
                for h,rows in test.groupby("fold"):
                    tr = dev[dev.fold!=h]
                    e = torch.tensor(targets[f"e_{h}"]).double()
                    y = torch.tensor(tr.y.to_numpy(),dtype=torch.long)
                    joint = tr.groupby(["person","y"]).ngroup().to_numpy()
                    base = torch.zeros_like(e)
                    for c in y.unique():
                        q = e[y==c].clone()
                        col = q.sum(0)
                        col[c] = 0
                        x = (1-q[:,c,None])*(col/col.sum())
                        x[:,c] = q[:,c]
                        base[y==c] = x
                    b = torch.tensor(pd.DataFrame((e-base).numpy()).groupby(joint).transform("mean").values)
                    negative_rows += int(((e-b)<-1e-12).any(1).sum())
                    total_rows += len(e)
                    for seed in a["seeds"]:
                        zh,ze,zp = torch.tensor(a[f"fit_{h}_{seed}"]).double()
                        # Score the exact subtraction with an arbitrary signed coefficient matrix.
                        for key,z in [("E",ze),("P",zp)]:
                            row = obj.loc[ds,t,h,seed,key]
                            pref = loss(zh,e,y)-loss(z,e,y)
                            rest = loss(zh,e-b,y)-loss(z,e-b,y)
                            err_loss.extend([abs(pref.item()-row.E_gain),abs(rest.item()-row.without_between)])
                        pred = a[f"z_{h}_{seed}"][2].argmax(-1)
                        if len(pred)==len(test):
                            pred = pred[test.fold==h]
                        for person in rows.person.unique():
                            keep = rows.person==person
                            x = f1_score(rows.y[keep],pred[keep],average="macro",
                                         labels=np.arange(e.shape[1]),zero_division=0)
                            err_f1.append(abs(100*x-f1.loc[ds,t,person,seed]))
    assert len(err_loss)==2*len(obj) and len(err_f1)==len(f1)
    assert max(err_f1)<1e-10 and max(err_loss)<1e-11
    print(len(err_loss),"loss differences, max error",max(err_loss))
    print(len(err_f1),"held-out F1 values, max error",max(err_f1))
    print(negative_rows,"of",total_rows,"rows have negative entries after direct subtraction")


if __name__=="__main__":
    example()
    verify()
