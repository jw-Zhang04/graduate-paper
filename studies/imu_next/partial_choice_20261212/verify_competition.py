"""Check competing-audio predictions and report joint stability of the six gap contrasts."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from design import HERE, PRIVATE, SEEDS, K, LEVELS, meta, weights, save
from bootstrap import score_weighted

OUT = HERE / "diagnostics"


def replay(data, cache, p):
    with np.load(cache/PRIVATE/"dev.npz") as f:
        np.testing.assert_array_equal(f["record"],data.record)
        raw = {x:f[x] for x in ["acc","natural","shifts","latitude"]}
    roles = pd.read_csv(HERE/"roles.csv")
    assignments = pd.read_csv(OUT/"competitor_pairs.csv").drop_duplicates("record").set_index("record")
    rows = []
    idx = pd.Index(data.record)
    for d,m in np.ndindex(2,2):
        r, u = (2*d+m)%3, (d+m)%2
        v = roles[(roles.direction==0)&(roles["round"]==r)]
        k = (0,11,27,39)[2*d+m]
        x, y, test = [],[],[]
        a = idx.get_indexer(v.A)
        for row in v.itertuples():
            src = idx.get_loc(row.A)
            background = idx.get_loc(row.B if d==0 else row.C)
            donor = assignments.loc[row.A,"near_record" if m==0 else "far_record"]
            assert donor in (row.B,row.C)
            donor = idx.get_loc(donor)
            for i,slot,h in [(src,1,src)]+[(background,j,donor) for j in range(3)]:
                x.append(np.r_[raw["acc"][i,u,slot], raw["natural"][h,slot], raw["latitude"][i]])
                y.append(data.class_id.iloc[i])
            for h,end in np.ndindex(5,2):
                test.append(np.r_[raw["acc"][src,u,2*end], raw["shifts"][src,h,end], raw["latitude"][src]])
        model = ExtraTreesClassifier(n_estimators=128,criterion="entropy",class_weight="balanced",
                                      max_features="sqrt",random_state=int(SEEDS[k]),n_jobs=1,bootstrap=False)
        observed = model.fit(x,y).predict(test).reshape(len(a),5,2)
        expected = p[d,m,u,k][:,a].transpose(1,0,2)
        np.testing.assert_array_equal(observed,expected)
        rows.append(dict(rotation=r,direction=d,condition=m,unit=u,seed=SEEDS[k],
                         predictions=expected.size,mismatch=(observed!=expected).sum()))
    save(pd.DataFrame(rows),"diagnostics/competition_replay.csv")


def analyze(dev,p):
    people, sample = weights(dev)
    w = np.vstack((np.ones(len(people)),sample)).astype(np.float32)
    pi = np.repeat(np.searchsorted(people,dev.person),2)
    y = np.repeat(dev.class_id.to_numpy(),2)
    z = p.reshape(*p.shape[:-2],-1)
    weighted,_ = score_weighted(y,pi,w,z)
    for d,h,u,v in np.ndindex(2,2,2,5):
        i = (d,h,u,0,v)
        direct = 100*f1_score(y,z[i],average="macro",labels=np.arange(K),zero_division=0,
                              sample_weight=w[1,pi])
        np.testing.assert_allclose(direct,weighted[(1,)+i],rtol=0,atol=1e-8)
    # draws, direction, near/far, native/g, seed, overlap
    gap = weighted[:,:,:,0]-weighted[:,:,:,1]
    diff = (gap[:,:,1]-gap[:,:,0]).mean(axis=2)
    changes = np.concatenate((diff,(diff[:,:,3]-diff[:,:,0])[:,:,None]),axis=2)
    overall = changes.mean(axis=1)
    sd = overall[1:].std(axis=0,ddof=1)
    critical = np.quantile(np.max(np.abs(overall[1:]-overall[0])/sd,axis=1),.95)
    f1 = pd.read_csv(OUT/"competitor_changes.csv")
    f1 = f1[(f1.method=="native_minus_g") & (f1.metric=="macro_f1")].set_index("h")
    # Per-person accuracy uses one vote per window, averaging the two fixed backgrounds and seeds.
    hit = (z == y).mean(axis=(0,3))
    shift = 100*((hit[1,0]-hit[1,1])-(hit[0,0]-hit[0,1]))
    shift = np.vstack((shift,shift[3]-shift[0]))
    person = np.array([shift[:,pi == i].mean(axis=1) for i in range(len(people))])
    rows = []
    for k,h in enumerate([str(v) for v in LEVELS]+["83minus0"]):
        value = overall[0,k]
        np.testing.assert_allclose(value,f1.loc[h,"far_minus_near"],atol=1e-8)
        rows.append(dict(h=h,delta_f1=value,sim_low=value-critical*sd[k],sim_high=value+critical*sd[k],
                         with_B=changes[0,0,k],with_C=changes[0,1,k],
                         people_acc_pos=(person[:,k]>1e-10).sum(),people_acc_neg=(person[:,k]<-1e-10).sum()))
    save(pd.DataFrame(rows),"diagnostics/competition_checks.csv")


if __name__ == "__main__":
    ap=ArgumentParser()
    ap.add_argument("cache",type=Path)
    args=ap.parse_args()
    with threadpool_limits(limits=1), np.load(OUT/"competitor_predictions.npz") as f:
        np.testing.assert_array_equal(f["seeds"],SEEDS)
        dev=meta("dev")
        p=f["pred"]
        replay(dev,args.cache,p)
        analyze(dev,p)
