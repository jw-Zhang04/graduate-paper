"""Hold models fixed. Can their trial-referenced score component move the same decisions?"""
from observe import DIR, OUT, DEST, combine, offset, predictions
from allocation import FOLDS, SEEDS, np, pd, tables
from score_assignment import describe, INDEX

KEYS = ["version","pair","h","seed","person"]
SUMMARY = ["F1","first","last","average","residual","net","first_net","last_net","average_net"]


def slope(b,m):
    return (b*m).sum()/(b*b).sum()


def compare_person(y,z0,z1,delta):
    # delta includes the actual reference, all alternate donors, and the leave-one-score-out check.
    a,c = z0.argmax(1),z1.argmax(1)
    first,last = (z0+delta).argmax(2),(z1-delta).argmax(2)
    assert np.array_equal(first,(z0/2+delta/2).argmax(2))

    def f1(p):
        k = 6
        cm = np.bincount(y*k+p,minlength=k*k).reshape(k,k)
        return 200*np.mean(cm.diagonal()/(cm.sum(0)+cm.sum(1)))

    f0,f1end = f1(a),f1(c)
    x0,x1 = a==y,c==y
    fixes,harms = (~x0)&x1,x0&~x1
    net = x1.sum()-x0.sum()
    results = []
    for l,r in zip(first,last,strict=True):
        low,high = f1(l)-f0,f1end-f1(r)
        n0,n1 = (l==y).sum()-x0.sum(),x1.sum()-(r==y).sum()
        avg = (low+high)/2
        row = dict(zip(SUMMARY,[f1end-f0,low,high,avg,f1end-f0-avg,net,n0,n1,(n0+n1)/2],strict=True))
        add,remove = (l==y)==x1,(r==y)==x0
        for tag,mask in (("fix",fixes),("harm",harms)):
            row[tag] = mask.sum()
            row[tag+"_first"] = (mask&add).sum()
            row[tag+"_last"] = (mask&remove).sum()
            row[tag+"_both"] = (mask&add&remove).sum()
            row[tag+"_neither"] = (mask&~(add|remove)).sum()
        same = x0==x1
        row["extra_first"] = (same&~add).sum()
        row["extra_last"] = (same&~remove).sum()
        # Net score of the added component on windows with no change of correctness at the endpoints.
        row["extra_first_net"] = n0-row["fix_first"]+row["harm_first"]
        row["extra_last_net"] = n1-row["fix_last"]+row["harm_last"]
        assert row["extra_first_net"]==((l[same]==y[same]).sum()-x0[same].sum())
        assert row["extra_last_net"]==(x1[same].sum()-(r[same]==y[same]).sum())
        results.append(row)
    return pd.DataFrame(results)


def examine(held,z0,z1,b,hard,meta):
    k = 6
    u = np.searchsorted(np.sort(held.person.unique()),held.person)
    y = held.y.to_numpy()
    g = u*k+y
    w = (1/np.bincount(g))[g]
    diff = z1-z0
    m = np.stack([np.bincount(g,col*w) for col in diff.T],axis=1).reshape(b.shape)
    np.testing.assert_allclose(b.sum(0),0,atol=1e-10)
    np.testing.assert_allclose(b.sum(2),0,atol=1e-10)
    assert not b[:,np.arange(k),np.arange(k)].any()
    lam = slope(b,m)
    shift = lam*b
    np.testing.assert_allclose(((diff-shift[u,y])*b[u,y]*w[:,None]).sum(),0,atol=1e-11)
    np.testing.assert_allclose(np.mean([np.sum(a*a) for a in shift]),np.sum(shift[u,y]**2*w[:,None])/len(b),atol=1e-12)
    ce = slope(hard,m)*hard
    same_size = lam*np.linalg.norm(b)/np.linalg.norm(hard)*hard
    np.testing.assert_allclose(np.linalg.norm(shift),np.linalg.norm(same_size),rtol=1e-12)
    total = ((diff-diff.mean(1,keepdims=True))**2*w[:,None]).sum()
    cells = dict(**meta,slope=lam,B_score=(b*m).sum()/(len(b)*k),share=(shift**2).sum()/total)
    assert 0<=cells["share"]<=1+1e-12
    cells["ce_share"] = (ce**2).sum()/total
    people,edges = [],[]
    for i,(who,ix) in enumerate(held.groupby("person",sort=True).indices.items()):
        assert (u[ix]==i).all()
        others = np.arange(len(b))!=i
        # Center the remaining people separately for each true action.
        coef = slope(b[others]-b[others].mean(0),m[others]-m[others].mean(0))
        moves = np.concatenate([shift,coef*b[i:i+1],ce[i:i+1],same_size[i:i+1]],axis=0)
        scores = compare_person(y[ix],z0[ix],z1[ix],moves[:,y[ix]])
        actual = scores.iloc[i]
        uniform = scores.iloc[:len(b)].mean()
        extra = [("omit",scores.iloc[-3]),("ce",scores.iloc[-2]),("ce_equal",scores.iloc[-1])]
        for name,value in [("matched",actual),("uniform",uniform),("difference",actual-uniform),
                           *extra,("matched-ce",actual-scores.iloc[-2]),("matched-ce_equal",actual-scores.iloc[-1])]:
            people.append(dict(**meta,person=who,mode=name,**value.to_dict()))
        # Count a strict overlap only when the same wrong class is recovered as well.
        a,c = z0[ix].argmax(1),z1[ix].argmax(1)
        change = shift[i,y[ix]]
        l,r = (z0[ix]+change).argmax(1),(z1[ix]-change).argmax(1)
        for event,flag,wrong in (("fix",(a!=y[ix])&(c==y[ix]),a),("harm",(a==y[ix])&(c!=y[ix]),c)):
            code = y[ix]*k+wrong
            for pos in np.unique(code[flag]):
                msk = flag&(code==pos)
                both = msk&((l==y[ix])==(c==y[ix]))&((r==y[ix])==(a==y[ix]))
                edges.append(dict(**meta,person=who,event=event,truth=pos//k,wrong=pos%k,
                                  total=msk.sum(),both=both.sum(),exact=(msk&(l==c)&(r==a)).sum()))
    return cells,people,edges


def main(directory=DIR,versions=(("original",OUT),("regrouped",DEST))):
    data,test = tables("MOT")
    people,cells,edges = [],[],[]
    with np.load(directory/"MOT.npz") as f,np.load(DIR/"control_refs.npz") as hard:
        for h in FOLDS:
            trial = data[(data.fold==h)&(data.view!="other")]
            held = test[test.fold==h]
            keep = (held.person!=1).to_numpy()
            held = held[keep].reset_index(drop=True)
            assert len(set(held.person)) in (5,6)
            for version,root in versions:
                dev = offset(trial,f,version,h,True,6,1)
                for seed in SEEDS:
                    key = f"fold{h}_{seed}"
                    scale = pd.read_csv(root/"MOT"/(key+".csv"))
                    z,rs = predictions(root,"MOT",key)
                    assert len(rs)==6
                    for a,arms in (("V",rs),("E",["P"])):
                        b = combine(dev,scale,a=="V")
                        for arm in arms:
                            info = dict(version=version,pair="V-R" if a=="V" else "E-P",h=h,seed=seed,arm=arm)
                            cell,rows,actions = examine(held,z[arm][keep].astype(float),z[a][keep].astype(float),b,hard[key],info)
                            edges.extend(actions)
                            cells.append(cell)
                            people.extend(rows)
    t = pd.DataFrame(people)
    c = pd.DataFrame(cells)
    assert len(c)==len(versions)*4*6*7 and len(t)==len(versions)*23*6*7*8
    paired = t.drop(columns="arm").groupby(["mode",*KEYS]).mean().reset_index()
    x = paired[paired["mode"]=="matched"].set_index(KEYS).sort_index()
    old = pd.read_csv(directory/"alignment.csv").query("source=='trial23'").set_index(KEYS).sort_index()
    pd.testing.assert_index_equal(x.index,old.index)
    np.testing.assert_allclose(x.F1,old.F1,atol=1e-10)
    grp = ["version","pair","h","seed"]
    np.testing.assert_allclose(c.groupby(grp).B_score.mean(),old.groupby(grp).B_score.mean(),atol=1e-11)
    np.testing.assert_allclose(x.net,x.fix-x.harm,atol=1e-10)
    np.testing.assert_allclose(x.average+x.residual,x.F1,atol=1e-10)
    results = []
    keys = ["version","pair","mode"]
    for name,g in paired.groupby(keys):
        frame = g.set_index(INDEX)
        for metric in SUMMARY:
            s = frame[metric]
            results.append(describe(s,**dict(zip(keys,name)),metric=metric,total=s.sum()))
    events = pd.DataFrame(edges)
    assert (events.exact<=events.both).all()
    units = np.where(events.pair=="V-R",6,1)
    events[["total","both","exact"]] = events[["total","both","exact"]].div(units,axis=0)
    for key in ("fix","harm"):
        part = events[events.event==key].groupby(KEYS)[["total","both"]].sum().reindex(x.index,fill_value=0)
        np.testing.assert_allclose(part,x[[key,key+"_both"]],atol=1e-9)
    by_person = events.groupby(["version","pair","event","truth","wrong","person"])[["total","both","exact"]].sum()
    by_person.to_csv(directory/"score_people.csv")
    by_person.groupby(level=[0,1,2,3,4]).sum().to_csv(directory/"score_actions.csv")
    t.to_csv(directory/"score_rows.csv",index=False)
    c.to_csv(directory/"score_cells.csv",index=False)
    pd.DataFrame(results).to_csv(directory/"score_summary.csv",index=False)
    paired.groupby(keys)[[x for x in paired if x not in SUMMARY+KEYS+["mode"]]].sum().to_csv(directory/"score_events.csv")
    print(paired.groupby(keys)[["F1","first","last","average","residual"]].mean().round(4).to_string())


if __name__=="__main__":
    main()
