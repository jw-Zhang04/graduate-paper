"""Keep changes of reference population separate from variation over student seeds."""
from itertools import combinations
from refit import DEST, PANELS, VIEWS, FOLDS, SEEDS, np, pd, appearances
from allocation import tables, total, OUT
from score_assignment import describe, INDEX


def cosine(x,y):
    return (x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum())


def orientation(f,t,weight,g,k):
    m = total(f["E"],g,weight).reshape(-1,k,k)
    p = total(f["P"],g,weight).reshape(-1,k,k)
    # Correct order is ascending participant, then native action, then output category.
    ix = np.arange(k)
    assert (t.y.to_numpy()==g%k).all()
    np.testing.assert_array_equal(t.person,np.sort(t.person.unique())[g//k])
    np.testing.assert_allclose(m[:,ix,ix],p[:,ix,ix],atol=1e-10,rtol=0)
    m[:,ix,ix] = p[:,ix,ix] = 0
    c = m/m.sum(2,keepdims=True)
    pshare = p/p.sum(2,keepdims=True)
    plan = t[["person","fold"]].drop_duplicates().sort_values("person").reset_index(drop=True)
    assert len(plan)==len(c)
    for _,part in plan.groupby("fold"):
        assert np.ptp(pshare[part.index],axis=0).max() < 2e-6
    return m-p,c


def stability(panel):
    root = DEST/panel
    train,test = tables(panel)
    groups = pd.read_csv(root/"groups.csv")
    teachers = pd.read_csv(root/"teachers.csv")
    assert len(groups)==train.person.nunique()*3 and len(teachers)==12
    k = train.y.nunique()
    summary,pairs = [],[]
    for h in FOLDS:
        earlier = train[train.fold!=h].reset_index(drop=True)
        data = groups[groups.h==h].set_index("person").sort_index()
        np.testing.assert_array_equal(earlier.person.map(data.old),earlier.fold)
        new = earlier.assign(fold=earlier.person.map(data.v))
        for row in teachers[teachers.h==h].itertuples():
            for people, table in ((row.outer,test[test.fold==h]),(row.score,new[new.fold==row.v]),
                                  (row.teacher,new[new.fold!=row.v])):
                assert set(map(int,people.split()))==set(table.person)
        matches = [ij for _,f in data.reset_index(drop=True).groupby(["old","v"])
                   for ij in combinations(f.index,2)]
        a,b = np.array(matches).T
        for s in SEEDS:
            key = f"fold{h}_{s}"
            with np.load(VIEWS/panel/(key+".npz")) as old, np.load(root/(key+".targets.npz")) as newq:
                ids = old["ids"]
                np.testing.assert_array_equal(ids,newq["ids"])
                t,g,w = appearances(earlier,ids)
                x,c = orientation({"P":old["q_syncPG"],"E":old["q_syncE"]},t,w,g,k)
                z,d = orientation(newq,new.iloc[ids].reset_index(drop=True),w,g,k)
            first,second = c[a]-c[b],d[a]-d[b]
            tag = dict(panel=panel,h=h,seed=s)
            summary.append(dict(**tag,n=len(data),matched_people=len(set(a)|set(b)),pairs=len(matches),
                                b_inner=(x*z).sum()/len(x)/k,b_cos=cosine(x,z),
                                pair_cos=cosine(first,second)))
            for j,(u,v) in enumerate(matches):
                pairs.append(dict(**tag,person=int(data.index[u]),other=int(data.index[v]),
                                  inner=(first[j]*second[j]).sum(),ratio_cos=cosine(first[j],second[j])))
    return summary,pairs


def read(root,panel):
    d = pd.read_csv(root/panel/"scores.csv.gz")
    levels = d.groupby([*INDEX,"branch"])[["F1","NLL","stairs"]].mean()
    for pair in ["E-P","V-P","V-R","R-A","A-P"]:
        a,b = pair.split("-")
        yield pair,levels.xs(a,level="branch")-levels.xs(b,level="branch")


def compare(panel):
    a,b = dict(read(OUT,panel)),dict(read(DEST,panel))
    rows,people = [],[]
    for pair in a:
        pd.testing.assert_index_equal(a[pair].index,b[pair].index)
        u,v = [f[pair].F1.groupby("person").mean() for f in [a,b]]
        people.append(pd.DataFrame(dict(panel=panel,pair=pair,original=u,regrouped=v,change=v-u)))
        for key,df in [("original",a[pair]),("regrouped",b[pair]),("change",b[pair]-a[pair])]:
            for metric in df:
                g = df[metric].groupby("person").mean()
                half = df[metric].unstack("seed")
                leave = [half.drop(columns=s).mean(1) for s in half]
                rows.append(describe(df[metric],panel=panel,pair=pair,phase=key,metric=metric,
                                     excluding_two=g.sort_values().iloc[2:].mean(),
                                     min_down=min((d<-1e-9).sum() for d in leave),
                                     max_down=max((d<-1e-9).sum() for d in leave),
                                     min_mean=min(d.mean() for d in leave),max_mean=max(d.mean() for d in leave)))
    return rows,people


if __name__=="__main__":
    cells,pairs,deltas,persons = [],[],[],[]
    for panel in PANELS:
        by,p = stability(panel)
        cells.extend(by)
        pairs.extend(p)
        print(panel,"checked scoring tables",flush=True)
    pd.DataFrame(cells).to_csv(DEST/"stability.csv",index=False)
    pd.DataFrame(pairs).to_csv(DEST/"matched.csv",index=False)
    if (DEST/"joint.csv").exists():
        for panel in PANELS:
            row,frame = compare(panel)
            deltas.extend(row)
            persons.extend(frame)
        pd.DataFrame(deltas).to_csv(DEST/"change.csv",index=False)
        pd.concat(persons).to_csv(DEST/"paired_people.csv")
