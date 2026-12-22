"""Exploratory, same-recording check of the two pre-specified false alarms.
Estimate each person's excess reference mass for jogging on one half and
compare with the other half's Plus_G minus Minus_G margin and calls.
"""
from direction_results import BASE,DEST,PRED,ACTIONS,ce
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def responses():
    test = pd.read_csv(BASE/"evaluation.csv.gz")
    with np.load(BASE/"ref_acc.npz") as source:
        ref = source["reference"].astype(float)
        valid = source["valid"]
    ref[valid] /= ref[valid].sum(1,keepdims=True)
    assert valid.sum()==21268
    for h in range(4):
        mask = test.fold==h
        group = test[mask].reset_index(drop=True)
        changes, controls = [], []
        for seed in ce.SEEDS:
            name = f"fold{h}_{seed}"
            with np.load(PRED/(name+".npz")) as archive, np.load(BASE/name/"scores.npz") as old:
                def jog(z):
                    z = z.astype(float)
                    gap = z[:,1]-np.delete(z,1,axis=1).max(1)
                    return np.column_stack((gap,100.*(z.argmax(1)==1)))
                changes.append(jog(archive["Plus_G_600"])-jog(archive["Minus_G_600"]))
                controls.append(np.column_stack([jog(old[a])[:,0] for a in ("CE","G2")]))
        delta = np.mean(changes,axis=0)
        control = np.mean(controls,axis=0)
        for c in (0,2):
            parts = []
            for u,g in group[group.y==c].groupby("person"):
                assert g.start_ns.is_monotonic_increasing
                for half,ix in enumerate(np.array_split(g.index.to_numpy(),2)):
                    j = ix[valid[mask][ix]]
                    assert len(j)>=38
                    q = ref[mask][j].mean(0)
                    parts.append([u,half,len(j),q[1],1-q[c],*control[ix].mean(0),*delta[ix].mean(0)])
            t = pd.DataFrame(parts,columns="person half paired jog_mass other_mass CE G2 margin calls".split())
            for half in (0,1):
                a = t[t.half==half].set_index("person")
                b = t[t.half!=half].set_index("person")
                excess = a.jog_mass-a.other_mass*(a.jog_mass.sum()/a.other_mass.sum())
                assert len(a)==12 and abs(excess.sum())<1e-12
                for u in a.index:
                    yield (h,u,ACTIONS[c],half,int(a.paired[u]),excess[u],a.other_mass[u],
                           a.CE[u],a.G2[u],b.margin[u],b.calls[u])


def main():
    r = pd.DataFrame(responses(),columns="h person action source_half paired excess other_mass CE G2 margin calls".split())
    assert len(r)==192 and not r.duplicated(list(r.columns[:4])).any()
    r.to_csv(DEST/"halves.csv",index=False)
    rng = np.random.default_rng(22122026)
    # Keep the two halves and both actions together under a within-fold permutation.
    idx = rng.random((50000,4,12)).argsort(axis=2)
    rows = []
    for c,g in r.groupby("action"):
        data = g.sort_values(["h","person","source_half"])
        def ranks(k):
            return rankdata(data[k].to_numpy().reshape(4,12,2),axis=1)-6.5
        for metric in ["margin","calls"]:
            x,y = ranks("excess"),ranks(metric)
            denom = np.linalg.norm(x)*np.linalg.norm(y)
            corr = (x*y).sum()/denom
            perm = sum((x[h][idx[:,h]]*y[h]).sum((1,2)) for h in range(4))/denom
            lo,hi = np.percentile(perm,[2.5,97.5])
            high = g.excess>0
            # Residualize only on the source half. This does not establish causation.
            controls = np.column_stack([ranks(k).ravel() for k in ("CE","other_mass","G2")])
            def partial(m):
                a = controls[:,:m]
                v = np.column_stack([x.ravel(),y.ravel()])
                res = v-a@np.linalg.lstsq(a,v,rcond=None)[0]
                return np.corrcoef(res.T)[0,1]
            halves = [np.corrcoef(x[:,:,s].ravel(),y[:,:,s].ravel())[0,1] for s in (0,1)]
            rows.append([c,metric,corr,lo,hi,int(high.sum()),g.loc[high,metric].mean(),
                         g.loc[~high,metric].mean(),*((x*y).sum((1,2))>0).astype(int),
                         *halves,partial(1),partial(2),partial(3)])
    cols = ("action metric rank_corr null_lo null_hi positive_n positive other h0 h1 h2 h3 "
            "first_to_last last_to_first control_ce plus_mass plus_g2")
    out = pd.DataFrame(rows,columns=cols.split())
    out.to_csv(DEST/"half_alignment.csv",index=False)
    print(out.round(5).to_string(index=False))


if __name__=="__main__":
    main()
