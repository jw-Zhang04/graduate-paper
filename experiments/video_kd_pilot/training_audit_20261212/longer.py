"""Read-only late-epoch check of the three original seeds with training-only BN updates."""
import numpy as np
import pandas as pd

from source_audit import RESULTS
from students import configure, old_dir, margin, refresh_bn, predict, OLD
from score import network, get_data
from collect import read_scores, metrics


def main():
    configure()
    raw = read_scores(RESULTS,"replay")
    cols=["fold","seed","arm","epoch","f1","auc","nll","train_f1","train_auc","train_nll"]
    early = raw[raw.arm.isin(["ce","kd"])][cols]
    rows=[]
    for fold in range(4):
        _,(x,y,v,vy)=get_data("rlvs_full",fold)
        for arm in ("ce","kd"):
            for seed in OLD:
                folder=old_dir(fold,seed,arm)
                ref=pd.read_csv(folder/"development.csv").set_index("epoch")
                for e in (45,60):
                    model=refresh_bn(network(folder,f"epoch_{e}.pt"),x)
                    a=metrics(y.numpy(),margin(predict(model,x))[None,:])
                    b=metrics(vy.numpy(),margin(predict(model,v))[None,:])
                    np.testing.assert_allclose([b["f1"][0],b["nll"][0]],ref.loc[e,["val_f1","val_nll"]],
                                               atol=1.e-6,rtol=0)
                    rows.append(dict(fold=fold,seed=seed,arm=arm,epoch=e,**{k:v[0] for k,v in b.items()},
                                     **{"train_"+k:v[0] for k,v in a.items()}))
    all_data=pd.concat([early,pd.DataFrame(rows)[cols]],ignore_index=True)
    assert len(all_data)==24*7
    all_data.to_csv(RESULTS/"historical_60.csv",index=False)
    print(all_data.groupby(["arm","epoch"])[cols[4:]].mean().round(5))


if __name__=="__main__":
    main()
