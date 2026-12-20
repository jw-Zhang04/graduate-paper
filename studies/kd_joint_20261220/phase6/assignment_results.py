"""Action-level paired differences with an unused assignment in the unseen role."""
import numpy as np
import pandas as pd
from rivals import inputs, OUT, SEEDS


def effects(ds,t):
    test,profiles,base = inputs(ds,t)
    with np.load(OUT/ds/"assignment.npz") as a:
        z = np.stack([[a[f"{t}_{h}_{s}"] for s in SEEDS] for h in range(len(base))])
        bits = np.stack([[a[f"bits_{h}_{s}"] for s in SEEDS] for h in range(len(base))])
    for p,rows in test.groupby("person"):
        g,y = rows.fold.iat[0],rows.y.to_numpy()
        ix = np.arange(len(y))
        ref = base[g,:,0][:,rows.index,:].copy()
        ref[:,ix,y] = -np.inf
        r = ref.argmax(-1)
        assert (bits[g,:,g]==-1).all() and (r!=y).all()
        part = z[:,:,:,rows.index,:].astype(float)
        margin = part[:,:,:,ix,y]-np.take_along_axis(part,r[None,:,None,:,None],axis=-1)[...,0]
        acc = (part.argmax(-1)==y)*100.
        for h in range(len(base)):
            if g==h:
                continue
            d = np.stack([profiles[h,p,c] for c in y])
            delta = d[ix,r]
            sign = bits[h,:,g][:,y]*2-1
            assert (np.abs(sign)==1).all()
            for role,model in [("seen",h),("unseen",g)]:
                values = {}
                correct = sign*(acc[model,:,0]-acc[model,:,1])
                values["fixed"] = (correct>0).sum(1)
                values["lost"] = (correct<0).sum(1)
                values["same_top"] = (part[model,:,0].argmax(-1)==part[model,:,1].argmax(-1)).sum(1)
                for key,mask in [("up",delta>0),("down",delta<0),("all",np.ones_like(delta,bool))]:
                    values["n_"+key] = mask.sum(1)
                    for metric,k in [(margin,"margin"),(acc,"accuracy")]:
                        change = sign*(metric[model,:,0]-metric[model,:,1])
                        values[k+"_"+key] = (change*mask).sum(1)
                yield pd.DataFrame(values).assign(dataset=ds,teacher=t,role=role,person=p,seed=SEEDS,h=h,g=g)


def aggregate(raw,keys):
    x = raw.groupby(keys)[[k for k in raw if k.startswith(("n_","margin_","accuracy_"))]+["fixed","lost","same_top"]].sum()
    for k in ("fixed","lost","same_top"):
        x[k] *= 100./x.n_all
    for col in ("margin","accuracy"):
        for key in ("up","down","all"):
            x[col+"_"+key] /= x["n_"+key].replace(0,np.nan)
        x[col+"_gap"] = x[col+"_up"]-x[col+"_down"]
    np.testing.assert_allclose(x.fixed-x.lost,x.accuracy_all,atol=1e-12)
    return x


if __name__=="__main__":
    raw = pd.concat([r for ds in ("USC","MOT") for tag in ("tree","deep") for r in effects(ds,tag)])
    raw.to_csv(OUT/"assignment_rows.csv.gz",index=False)
    keys = ["dataset","teacher","role"]
    people = aggregate(raw,keys+["person"])
    samples = aggregate(raw,keys+["person","seed"])
    assert people.margin_gap.notna().all()
    seeds = samples.groupby(level=keys+["seed"]).mean()
    people.to_csv(OUT/"assignment_people.csv")
    seeds.to_csv(OUT/"assignment_seeds.csv")
    summary = people.groupby(level=keys).mean()
    summary["people_down"] = people.margin_gap.lt(0).groupby(level=keys).sum()
    summary["seeds_down"] = seeds.margin_gap.lt(0).groupby(level=keys).sum()
    # Resample shared seeds and people. Ratios use all repeated windows within each person.
    rng = np.random.default_rng(614)
    for label,block in samples.groupby(level=keys):
        n = block.index.get_level_values("person").nunique()
        p = rng.multinomial(n,np.ones(n)/n,20000)/n
        s = rng.multinomial(len(SEEDS),np.ones(len(SEEDS))/len(SEEDS),20000)
        assert len(block)==n*len(SEEDS)
        for metric in ("margin","accuracy"):
            means = []
            for key in ("up","down","all"):
                denom = block["n_"+key].to_numpy().reshape(n,-1)
                val = block[metric+"_"+key].fillna(0).to_numpy().reshape(n,-1)
                den = s@denom.T
                draws = (s@(val*denom).T)/np.where(den>0,den,1)
                means.append((p*draws).sum(1)/np.maximum(1e-12,(p*(den>0)).sum(1)))
            for k,dist in [("gap",means[0]-means[1]),("all",means[2])]:
                for suffix,q in [("_lo",.025),("_hi",.975)]:
                    summary.loc[label,metric+"_"+k+suffix] = np.quantile(dist,q)
    summary.to_csv(OUT/"assignment_summary.csv")
    print("Missing signs in person by seed cells",samples.margin_gap.isna().sum())
    print(summary.drop(columns=["n_down","n_all","n_up"]).round(4).to_string())
