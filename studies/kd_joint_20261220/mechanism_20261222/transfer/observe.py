"""Compare signed score alignment to actual changes of predicted class."""
from offline_refs import DIR, DEST
from allocation import OUT, VIEWS, PANELS, FOLDS, SEEDS, tables, np, pd
from outcomes import split_edges
from score_assignment import INDEX, describe


def deviation(ref, p, k):
    who = np.sort(ref.person.unique())
    g = np.searchsorted(who,ref.person)*k+ref.y.to_numpy()
    assert len(g)==len(p) and p.min()>0 and np.bincount(g,minlength=len(who)*k).min()>0
    np.testing.assert_allclose(p.sum(1),1,rtol=0,atol=2e-7)
    m = np.stack([np.bincount(g,col)/np.bincount(g) for col in p.T],axis=1).reshape(-1,k,k)
    m[:,np.arange(k),np.arange(k)] = 0
    share = m.sum(0)/m.sum((0,2))[:,None]
    b = m-m.sum(2,keepdims=True)*share
    np.testing.assert_allclose(b.sum(0),0,atol=1e-10)
    return b


def offset(ref,z,version,h,extra,k,exclude=None):
    keep = (ref.person!=exclude).to_numpy()
    out = {}
    for v in FOLDS:
        if h==v:
            continue
        p = z[f"{version}_{h}_{v}"+("_trial" if extra else "")].astype(float)
        out[v] = deviation(ref[keep], p[keep], k)
    return out


def combine(dev,scale,matched=True):
    b = 0.
    total = 0
    for v,tab in scale.groupby("v"):
        tab = tab.sort_values("y")
        n = int(tab.people.iloc[0])
        assert tab.people.nunique()==1 and np.array_equal(tab.y,np.arange(dev[v].shape[1]))
        b += n*dev[v]*(tab.scale.to_numpy()[None,:,None] if matched else 1.)
        total += n
    b /= total
    np.testing.assert_allclose(b.sum(0),0,atol=1e-10)
    return b


def each(y,z,a,bs,b,null,by_action=False):
    k = len(b)
    w = 1/(k*np.bincount(y)[y])
    ref = b[y]
    rows = np.arange(len(y))
    va = z[a].astype(float)
    pa = va.argmax(1)
    results = []
    for arm in bs:
        vb = z[arm].astype(float)
        pb = vb.argmax(1)
        x = (ref*(va-vb)).sum(1)
        d = ref[rows,pa]-ref[rows,pb]
        changed = pa!=pb
        fix,harm = changed&(pa==y),changed&(pb==y)
        other = changed&~fix&~harm
        _,_,score,_ = split_edges(y,pa,pb,k)
        pos = (score*(b>0)).sum(1)
        random = (score*null).sum(1)
        value = score.sum(1)
        terms = [np.bincount(y,w*t) for t in (x,x*changed,x*~changed,d,d*fix,d*harm,d*other)]
        results.append(np.column_stack([*terms,value,pos,value-pos,random,pos-random]))
    parts = np.mean(results,0)
    return parts if by_action else parts.sum(0)


FIELDS = "B_score B_changed B_same D_top D_fix D_harm D_switch F1 positive other expected_positive excess".split()


def check_overlap():
    from allocation import inputs
    d,x,raw,test,acc,ref = inputs("MOT")
    np.testing.assert_array_equal(ref,np.flatnonzero(d.view=="other"))
    np.testing.assert_array_equal(x[ref],acc)
    for signal in (x,raw):
        _,ix,n = np.unique(signal.reshape(len(d),-1),axis=0,return_inverse=True,return_counts=True)
        dup = d[n[ix.ravel()]>1]
        assert n.max()==2 and len(dup)==204 and set(dup.person)=={1} and set(dup.y)=={5}
        assert dup.groupby("trial").size().to_dict()=={5:102,13:102}
        np.testing.assert_array_equal(*[signal[g.index] for _,g in dup.groupby("trial")])
    assert ((d.view!="other")&(d.person!=1)).sum()==3070 and (test.person!=1).sum()==10269


def predictions(root,panel,key):
    with np.load(root/panel/(key+".npz")) as fits:
        rs = [a for a in fits if a.startswith("R")]
        z = {a:fits[a] for a in ["V",*rs]}
        if root==OUT:
            with np.load(VIEWS/panel/(key+".npz")) as old:
                z.update(P=old["syncPG"],E=old["syncE"])
        else:
            z.update(P=fits["P"],E=fits["E"])
    return z,rs


def audit(panel,version,root,directory=DIR):
    d,test = tables(panel)
    k = test.y.nunique()
    rows,actions = [],[]
    with np.load(directory/(panel+".npz")) as f:
        for h in FOLDS:
            mask = test.fold==h
            valid = mask.to_numpy()&f["valid"]
            held = test[mask].reset_index(drop=True)
            mode = {"same":offset(test[valid],f,version,h,False,k)}
            if panel=="MOT":
                trial = d[(d.fold==h)&(d.view!="other")]
                assert set(trial.person)==set(held.person) and set(trial.trial).isdisjoint(held.trial)
                mode["other_trial"] = offset(trial,f,version,h,True,k)
                mode["trial23"] = offset(trial,f,version,h,True,k,exclude=1)
            for s in SEEDS:
                key = f"fold{h}_{s}"
                scale = pd.read_csv(root/panel/(key+".csv"))
                z,rs = predictions(root,panel,key)
                for name,dev in mode.items():
                    for a,bs in [("V",rs),("E",["P"])]:
                        b = combine(dev,scale,a=='V')
                        null = (b>0).mean(0)
                        use = held[held.person!=1] if name=="trial23" else held
                        assert len(b)==use.person.nunique()
                        for i,(u,g) in enumerate(use.groupby("person",sort=True)):
                            parts = each(g.y.to_numpy(),{r:y[g.index] for r,y in z.items()},a,bs,b[i],null,True)
                            key = [version,panel,h,s,u,name,"V-R" if a=="V" else "E-P"]
                            rows.append([*key,*parts.sum(0)])
                            if name!="same":
                                actions.extend([*key,y,*part] for y,part in enumerate(parts))
    frame = pd.DataFrame(rows,columns=["version","panel","h","seed","person","source","pair",*FIELDS])
    np.testing.assert_allclose(frame.B_score,frame.B_changed+frame.B_same,atol=1e-11)
    np.testing.assert_allclose(frame.D_top,frame.D_fix+frame.D_harm+frame.D_switch,atol=1e-11)
    np.testing.assert_allclose(frame.F1,frame.positive+frame.other,atol=1e-10)
    old = pd.read_csv(root/panel/"people.csv").set_index(["pair","person"]).sort_index()
    for _,sub in frame.groupby("source"):
        value = sub.groupby(["pair","person"]).F1.mean()
        np.testing.assert_allclose(value,old.loc[value.index].F1,atol=1e-10)
    print(version,panel,len(frame),flush=True)
    return frame,pd.DataFrame(actions,columns=[*frame.columns[:7],"y",*FIELDS])


if __name__=="__main__":
    check_overlap()
    parts,actions = [],[]
    for version,root in [("original",OUT),("regrouped",DEST)]:
        for panel in PANELS:
            if version=="regrouped" and panel=="deep":
                continue
            frame,items = audit(panel,version,root)
            parts.append(frame)
            if len(items):
                actions.append(items)
    scores = pd.concat(parts)
    keys = ["version","panel","source","pair"]
    info = []
    for group,f in scores.groupby(keys):
        t = f.set_index(INDEX)
        for key in FIELDS:
            info.append(describe(t[key],**dict(zip(keys,group)),metric=key))
    pd.concat(actions).to_csv(DIR/"trial_actions.csv",index=False)
    scores.to_csv(DIR/"alignment.csv",index=False)
    pd.DataFrame(info).to_csv(DIR/"contrasts.csv",index=False)
