"""Qualify the actual scoring ensemble on the matched 12-person and full 18-person references."""
from residual import MODELS, HERE, ROOT, MEMBERS, soften, scores, np, pd, softmax
from allocation import VIEWS, FOLDS, tables, steps
from design import source


def metric(t, z, h, v, arm):
    y, who = t.y.to_numpy(), t.person.to_numpy()
    p = z.argmax(1)
    for u,n,f,loss,acc in scores(z,y,who):
        stair = p[(u==who)&(y<2)]
        walk = p[(u==who)&(y==2)]
        yield dict(h=h,v=v,person=u,n=n,arm=arm,F1=f,NLL=loss,accuracy=acc,
                   stairs=100*(stair<2).mean(),stairs_run=100*(stair==3).mean(),
                   stairs_walk=100*(stair==2).mean(),walk=100*(walk==2).mean())


def assess():
    d,test = tables("MOT")
    references = {"valid":np.ones(len(test),bool)}
    rows = []
    for h in FOLDS:
        t = d[d.fold!=h].reset_index(drop=True)
        tree = source("MOT",t,h)["E"].astype(float)
        target = np.full(tree.shape,np.nan,np.float32)
        for v in FOLDS:
            if v==h:
                continue
            tag = "".join(map(str,sorted([h,v])))
            ix = np.flatnonzero(d.fold.isin([h,v]))
            got = d.iloc[ix].reset_index(drop=True)
            logits = []
            for m in MEMBERS:
                with np.load(MODELS/f"held{tag}_{m}.npz") as saved:
                    np.testing.assert_array_equal(ix,saved["index"])
                    logits.append(saved["logits"])
            q = soften(logits)
            target[t.fold==v] = q[got.fold==v]
            for raw,ext in [(False,""),(True,"_trial")]:
                references[f"original_{h}_{v}"+ext] = q[(got.fold==h)&((got.view!="other")==raw)]
            selected = (got.fold==v)&(got.view=="other")
            use = (t.fold==v)&(t.view=="other")
            frame = test[test.fold==v][d.columns].reset_index(drop=True)
            for data in (got[selected],t[use]):
                pd.testing.assert_frame_equal(frame,data.reset_index(drop=True))
            assert len(frame.person.unique())==6
            for m,z in zip(MEMBERS,logits,strict=True):
                rows.extend(metric(frame,z[selected],h,v,f"member{m}"))
            raw_p = softmax(np.asarray(logits,dtype=float),axis=2).mean(0)
            rows.extend(metric(frame,np.log(raw_p[selected]),h,v,"ensemble"))
            rows.extend(metric(frame,np.log(tree[use])*2,h,v,"tree"))
            np.testing.assert_array_equal(raw_p[selected].argmax(1),q[selected].argmax(1))
        assert np.isfinite(target).all()
        references[f"train_E{h}"] = target
    data = pd.DataFrame(rows)
    ce12 = pd.read_csv(ROOT/"selection/results/MOT/inner.csv.gz").query("arm=='CE'")
    ce18 = pd.read_csv(VIEWS/"MOT"/"scores.csv.gz").query("arm=='CE'")
    assert len(ce12)==216 and len(ce18)==144
    assert all((g.step==steps("MOT",h)).all() for h,g in ce12.groupby("h"))
    en = data[data.arm=="ensemble"]
    assert en.n.sum()==10709*3
    for subjects,idx,n_seeds in [(ce12,["h","v","person","n"],3),
                                  (ce18.rename(columns={"h":"v"}),["v","person","n"],6)]:
        assert subjects.groupby(idx).seed.nunique().eq(n_seeds).all()
        assert set(map(tuple,en[idx].values))==set(map(tuple,subjects[idx].values))
    individual = pd.concat([data,ce12.rename(columns={"acc":"accuracy"}).assign(arm="CE12"),
                            ce18.assign(arm="CE18",v=ce18.h,h=-1)],ignore_index=True)
    per = individual.groupby(["v","person","arm"])[["F1","NLL","accuracy","stairs","stairs_run","stairs_walk","walk"]].mean()
    wide = per.F1.unstack()
    assert wide.shape==(24,7) and not wide.isna().any().any()
    boot = np.random.default_rng(22122026).integers(24,size=(25000,24))
    summary = []
    for arm in wide:
        x = wide.ensemble-wide[arm]
        lo,hi = np.percentile(x.to_numpy()[boot].mean(1),[2.5,97.5])
        fold = x.groupby("v").mean()
        summary.append(dict(arm=arm,**per.xs(arm,level="arm").mean().to_dict(),gap=x.mean(),low=lo,high=hi,
                            up=(x>1e-9).sum(),folds_up=(fold>0).sum(),
                            qualified=x.mean()>=2 and lo>0 and (fold>0).sum()>=3))
    individual.to_csv(HERE/"teacher_rows.csv",index=False)
    per.to_csv(HERE/"teacher_people.csv")
    result = pd.DataFrame(summary)
    result.to_csv(HERE/"teacher_summary.csv",index=False)
    np.savez(HERE/"MOT.npz",**references)
    print(result.round(4).to_string(index=False))


if __name__=="__main__":
    assess()
