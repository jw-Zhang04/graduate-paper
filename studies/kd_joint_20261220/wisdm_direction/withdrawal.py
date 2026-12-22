"""Post hoc same-window comparison of retaining or removing P after 300 steps."""
from direction_results import BASE,DEST,JOBS,PRED,ACTIONS,credit,summarize,KEY
from cohorts import wisdm_accel
from timing import SAVED,Student
from fit_direction import logits
import numpy as np
import pandas as pd
import torch


if __name__=="__main__":
    torch.set_num_threads(1)
    d,x,_ = wisdm_accel.build()
    pd.testing.assert_frame_equal(d,pd.read_csv(BASE/"evaluation.csv.gz").drop(columns="paired_row"))
    net = Student("motion",5)
    rows = []
    for h,s in JOBS:
        part = d[d.fold==h]
        raw = torch.from_numpy(x[part.index])
        data = (raw/raw.square().mean((1,2),keepdim=True).sqrt()).transpose(1,2).contiguous()
        name = f"fold{h}_{s}"
        model = torch.load(SAVED/(name+".pt"),map_location="cpu",weights_only=True)
        net.load_state_dict(model["P_to_G",600])
        restored = logits(net,data).argmax(1)
        with np.load(PRED/(name+".npz")) as scores:
            shared = scores["G2_600"].argmax(1)
            plus = scores["Plus_G_600"].argmax(1)
        for u,g in part.reset_index(drop=True).groupby("person"):
            y = g.y.to_numpy()
            a,b,c = restored[g.index],plus[g.index],shared[g.index]
            points = credit(y,a,b,5)
            fixed,harmed = (a==y)&(b!=y),(a!=y)&(b==y)
            for j,act in enumerate(ACTIONS):
                i = y==j
                rows.append([h,u,s,act,i.sum(),(i&(c==y)&(b!=y)).sum(),(i&fixed&(c==y)).sum(),
                             (i&fixed&(c!=y)).sum(),(i&harmed&(c!=y)).sum(),(i&harmed&(c==y)).sum(),
                             (i&(a!=b)&(a!=y)&(b!=y)).sum(),points[i].sum()])
    cols = "h person seed action n original_harm restored new_fix lost_gain new_harm switch credit"
    table = pd.DataFrame(rows,columns=cols.split())
    assert table.n.sum()==21407*6 and (table.restored<=table.original_harm).all()
    scores = pd.read_csv(DEST/"timing_people.csv.gz").query("side=='test' and step==600")
    v = scores.pivot(index=KEY,columns="arm",values="F1")
    change = table.pivot(index=KEY,columns="action",values="credit")
    np.testing.assert_allclose(change.sum(1),v.P_to_G-v.P_to_P,rtol=0,atol=1e-8)
    table.to_csv(DEST/"withdrawal_by_person.csv.gz",index=False)
    totals = table.groupby("action")[cols.split()[4:-1]].sum()
    ci = pd.DataFrame(summarize("WISDM",change.reset_index().assign(ds="WISDM"))).set_index("metric")
    result = totals.join(ci[["mean","low","high","up","down"]])
    result.to_csv(DEST/"withdrawal.csv")
    print(result.round(4).to_string())
    print(totals.sum().to_string())
