"""Only the teacher endpoint changes. No test participants or validation-based picking."""
import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from sklearn.metrics import f1_score

from uci_check import read_split, split, fit, OUT, LOCAL, ConvHAR, predict


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    x,y,people = read_split("train")
    frames,persons,checks,teachers,targets=[],[],[],[],[]
    for design, key in (("A",1121212),("B",1121221)):
        base=LOCAL/("uci" if design=="A" else "uci_B")
        cache=LOCAL/f"uci_early_{design}"
        groups=np.array_split(np.random.default_rng(key).permutation(np.unique(people)),5)
        for f,ids in enumerate(groups):
            tr,va,tx,vx,scaler=split(x,people,ids)
            args=tx,y[tr],vx,y[va],people[va]
            path=base/f"{f}_teacher_20261120"
            states=torch.load(path/"states.pt",weights_only=True)
            model=ConvHAR(32)
            ts=pd.read_csv(path/"scores.csv")
            teachers.append(ts.assign(design=design))
            with np.load(path/"predictions.npz") as prev:
                np.testing.assert_array_equal(prev["y"],y[va].numpy())
                np.testing.assert_array_equal(prev["people"],people[va])
                for epoch in (80,20):
                    model.load_state_dict(states[epoch])
                    np.testing.assert_array_equal(predict(model,vx).numpy(),prev[str(epoch)])
                    soft=predict(model,tx)
                    probs=(soft.double()/2).softmax(1)
                    q=probs[torch.arange(len(tr)),y[tr]]
                    targets.append(dict(design=design,fold=f,teacher_epoch=epoch,n=len(tr),
                        true_q=float(q.mean()),above_99=float((q>.99).double().mean()),
                        entropy=float(-torch.xlogy(probs,probs).sum(1).mean())))
            assert soft.shape==(len(tr),6) and not soft.requires_grad and torch.isfinite(soft).all()
            for seed in range(12001,12004):
                _,frame,pp=fit(f,8,"kd20",seed,*args,soft,cache=cache)
                frames.append(frame.assign(design=design))
                persons.append(pp.assign(design=design))
                with np.load(cache/f"{f}_kd20_{seed}"/"predictions.npz") as record:
                    truth=record["y"]
                    np.testing.assert_array_equal(record["people"],people[va])
                    np.testing.assert_array_equal(truth,y[va].numpy())
                    for r in frame.query("part=='val'").itertuples():
                        logits=record[str(r.epoch)].astype(float)
                        loss=logsumexp(logits,axis=1)-logits[np.arange(len(va)),truth]
                        f1=f1_score(truth,logits.argmax(1),average="macro")
                        checks.append(dict(design=design,fold=f,seed=seed,epoch=r.epoch,
                            nll_error=abs(loss.mean()-r.nll),f1_error=abs(f1-r.f1)))
                for method in ("kd","ce"):
                    case=base/f"{f}_{method}_{seed}"
                    with np.load(case/"predictions.npz") as ref:
                        np.testing.assert_array_equal(ref["people"],people[va])
                        np.testing.assert_array_equal(ref["y"],y[va].numpy())
                    frames.append(pd.read_csv(case/"scores.csv").assign(design=design))
                    persons.append(pd.read_csv(case/"subjects.csv").assign(design=design))
    scored=pd.concat(frames)
    subject=pd.concat(persons)
    for data in (scored,subject):
        data["teacher_epoch"]=data.method.map(dict(kd20=20,kd=80)).astype("Int64")
    pd.DataFrame(targets).to_csv(OUT/"teacher_targets.csv",index=False)
    check=pd.DataFrame(checks)
    keys=["design","method","seed","epoch"]
    assert len(scored)==2*5*3*3*5*2 and not scored.duplicated(keys+["part","fold"]).any()
    assert len(subject)==2*21*3*3*5 and not subject.duplicated(keys+["person"]).any()
    assert len(check)==150 and check.nll_error.max()<2e-6 and check.f1_error.max()<1e-12
    check.to_csv(OUT/"early_checks.csv",index=False)
    scored.to_csv(OUT/"early_scores.csv",index=False)
    subject.to_csv(OUT/"early_subjects.csv",index=False)
    pd.concat(teachers).groupby(["design","epoch","part"])[["f1","acc","nll"]].mean().to_csv(OUT/"teacher_means.csv")
    means=scored.groupby(["design","method","epoch","part"])[["f1","acc","nll"]].mean()
    means.to_csv(OUT/"early_means.csv")
    print(means.loc[(slice(None),slice(None),[40,160],"val"),:].round(4))
    val=scored[scored.part=="val"].set_index(["design","seed","fold","epoch","method"])[["f1","acc","nll"]]
    deltas=[]
    for method in ("ce","kd"):
        a=val.xs("kd20",level="method")-val.xs(method,level="method")
        deltas.append(a.reset_index().assign(contrast="kd20-"+method))
    pd.concat(deltas).to_csv(OUT/"early_paired.csv",index=False)
    print("teacher epoch comparison checked",len(check),flush=True)


if __name__=="__main__":
    main()
