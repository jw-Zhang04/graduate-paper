"""Use paired, saved decisions only. Working unit is person by seed, never an independent window."""
from choose import HERE, DATA, POINTS, choose, evaluation, f1, rates, np, pd
from readouts import SEEDS, INDEX, ACTIONS, LABELS, describe

MET = ["F1","acc","fix","harm",*ACTIONS[:5]]
TIME = HERE.parent/"timing"
NONPROBE = ["L","B","F","H","E","D","Pick","Bs","Fs","Hs","Es"]


def effects(x):
    # Factorials in the two late backgrounds; probes have only the M background.
    out = {}
    for suf,tag in [("","M"),("s","S"),("p","probe")]:
        if "B"+suf not in x:
            continue
        b,e,h,f = (x[c+suf] for c in "BEHF")
        out["encoder_"+tag] = (e-b+f-h)/2
        out["head_"+tag] = (h-b+f-e)/2
        out["interaction_"+tag] = f-e-h+b
        out["total_"+tag] = f-b
    for name in ["encoder","head","interaction","total"]:
        out[name] = (out[name+"_M"]+out[name+"_S"])/2
    np.testing.assert_allclose(out["head"]+out["encoder"],out["total"],atol=1e-10)
    for ref in ("B","E","H","D","F","L"):
        out["Pick-"+ref] = x["Pick"]-x[ref]
    out["Pick-Random"] = x["Pick"]-(x["E"]+x["H"])/2
    for arm in ("B","E","H","D","F"):
        out[arm+"-L"] = x[arm]-x["L"]
    return out


def score_person(data,meta,step,y,z,idx):
    ref = z["L"]==y
    for arm,p in z.items():
        native = rates(y,p,ref,len(idx))
        assert abs(native[1]-native[2]+native[3]-100*ref.mean())<1e-9
        data.append([*meta,step,arm,*native,*f1(idx[y],idx[p],5)])


def fate(y,z,arms):
    """Track how subsets defined by B and F fare under each intermediate route."""
    b,f = (z[c]==y for c in "BF")
    for a in arms:
        ok = z[a]==y
        gain,loss = f&~b,~f&b
        g,l,r,h,n,s = 100*np.mean([gain,loss,gain&ok,loss&~ok,~b&~f&ok,b&f&~ok],axis=1)
        assert abs(r-h+n-s-100*(ok.mean()-b.mean()))<1e-9
        yield [a,g,l,r,h,n,s]


def agreement(d,other,y,mode):
    # Rows are seeds. Compare distinct seeds on the same window or another of that person's same label.
    s,n = d.shape
    def pair(x,v):
        if mode in ("late","time","probe"):
            return (x*v).mean()
        if mode=="seed":
            return (x.sum(0)@v.sum(0)-(x*v).sum())/(s*(s-1)*n)
        assert mode=="peer"
        total = 0.
        for c in np.unique(y):
            u,w = x[:,y==c],v[:,y==c]
            assert u.shape[1]>1
            # Exclude each diagonal of the seed x seed and window x window products.
            total += (u.sum()*w.sum()-u.sum(1)@w.sum(1)-u.sum(0)@w.sum(0)+(u*w).sum())/(u.shape[1]-1)
        return total/(s*(s-1)*n)
    for sign in [1,-1]:
        src = (d==sign).astype(float)
        pos,neg = (pair(src,(other==t).astype(float)) for t in (sign,-sign))
        assert -1e-10<=pos+neg<=src.mean()+1e-10
        yield [mode,sign,100*src.mean(),100*pos,100*neg]


def load_dataset(ds,plan):
    frame = evaluation(ds,True)
    names = LABELS[ds].split()
    idx = np.array([ACTIONS.index("stairs" if c in ("up","down") else c) for c in names])
    scores,retention,pairs,actions,overlap = [],[],[],[],[]
    with np.load(HERE/f"{ds}.npz") as archive, np.load(TIME/f"{ds}.npz") as past:
        for h,t in frame.groupby("fold"):
            selected = plan.loc[ds,h]
            events = {}
            for seed in SEEDS:
                prefix = f"fold{h}_{seed}_"
                for step in POINTS:
                    suffix = "_"+str(step)
                    z = {a:archive[prefix+a+suffix] for a in ("B","F","H","E","D","Hs","Es")}
                    z["Pick"] = z[selected]
                    z["L"] = past[prefix+"LS10"+suffix]
                    for a,tag in [("Bs","MS"),("Fs","SS")]:
                        z[a] = past[prefix+(tag if step>600 else tag[0]*2)+suffix]
                    if step==1200:
                        for a in "BEHF":
                            z[a+"p"] = archive[prefix+"probe"+a+suffix]
                    assert all(v.shape==(len(t),) and v.max()<len(names) for v in z.values())
                    for u,ix in t.groupby("person").indices.items():
                        y = t.y.values[ix]
                        p = {a:v[ix] for a,v in z.items()}
                        meta = [ds,h,u,seed]
                        score_person(scores,meta,step,y,p,idx)
                        if step not in (600,1200):
                            continue
                        def event(a,b):
                            return (p[a]==y).astype(int)-(p[b]==y)
                        for suf in ("","s"):
                            for arm in "FEH":
                                events.setdefault((u,suf,step,arm),[]).append(event(arm+suf,"B"+suf))
                        if step==1200:
                            events.setdefault((u,"p",step,"F"),[]).append(event("Fp","Bp"))
                            for a in fate(y,p,["E","H","D","Pick"]):
                                retention.append([*meta,*a])
                            for j,act in enumerate(ACTIONS[:5]):
                                mask = idx[y]==j
                                anchor = p["L"][mask]==y[mask]
                                for arm in ["B","F","D","E","H","Pick","L"]:
                                    ok = p[arm][mask]==y[mask]
                                    actions.append([*meta,act,arm,*list(100*np.mean([~anchor&ok,anchor&~ok],axis=1))])
            for u,ix in t.groupby("person").indices.items():
                y = t.y.values[ix]
                for suf in ("","s"):
                    d = np.asarray(events[u,suf,1200,"F"])
                    # E-B and H-B share B with F-B. A reversal is impossible by definition.
                    e,hits = [np.asarray(events[u,suf,1200,c])!=0 for c in "EH"]
                    for sign in (1,-1):
                        mask = d==sign
                        counts = [100*(mask&c).mean() for c in (e&~hits,hits&~e,e&hits,~e&~hits)]
                        assert abs(sum(counts)-100*mask.mean())<1e-10
                        overlap.append([ds,u,suf or "m",sign,*counts])
                    tests = dict(seed=d,peer=d,late=events[u,"" if suf else "s",1200,"F"])
                    if not suf:
                        tests["probe"] = events[u,"p",1200,"F"]
                    for mode,after in tests.items():
                        for row in agreement(d,np.asarray(after),y,mode):
                            pairs.append([ds,u,suf or "m",*row])
                    for row in agreement(np.asarray(events[u,suf,600,"F"]),d,y,"time"):
                        pairs.append([ds,u,suf or "m",*row])
    return (pd.DataFrame(scores,columns=INDEX+["step","arm",*MET]),
            pd.DataFrame(retention,columns=INDEX+"arm correct damage kept_correct kept_damage extra_correct extra_damage".split()),
            pd.DataFrame(pairs,columns="ds person late compare sign initial same opposite".split()),
            pd.DataFrame(actions,columns=INDEX+["action","arm","fix","harm"]),
            pd.DataFrame(overlap,columns="ds person late sign E_only H_only either neither".split()))


def aggregate(table,by,cols):
    local = table.groupby(["ds",*by])[cols].mean().reset_index()
    overall = local.groupby(by)[cols].mean().reset_index().assign(ds="All")
    return pd.concat([local,overall],ignore_index=True)


def ceilings(vals,selected,step):
    """Post hoc upper bounds for one route per fold, including all six seeds. No policy exported."""
    rows = []
    cols = ["fix","harm","F1"]
    for ds in [*DATA,"All"]:
        def subset(df):
            return df if ds=="All" else df.loc[[ds]]
        def folded(a):
            return subset(vals[a][cols]).groupby(level=["ds","h"]).mean()
        h,e = folded("H"),folded("E")
        refs = {a:folded(a) for a in "FLB"}
        n = len(h)
        bits = (np.arange(1<<n)[:,None]>>np.arange(n))&1
        chosen = (selected.loc[h.index]=="E").to_numpy().astype(int)@(1<<np.arange(n))
        counts = subset(vals["F"]).groupby(level=["ds","h"]).size()
        results = []
        for name in h.index.get_level_values("ds").unique():
            take = h.index.get_level_values("ds")==name
            weights = counts[take].values/counts[take].sum()
            base = weights@h[take].values
            cand = base+bits[:,take]@(weights[:,None]*(e[take]-h[take]).values)
            reference = {a:weights@x[take].values for a,x in refs.items()}
            results.append((cand,reference["F"],max(x[2] for x in reference.values())))
        scored = np.stack([q for q,_,_ in results])
        combined = scored.mean(0)
        ref = np.mean([u for _,u,_ in results],axis=0)
        other = max(subset(vals[a]).groupby(level="ds").F1.mean().mean() for a in "FLB")
        np.testing.assert_allclose(combined[chosen],subset(vals["Pick"][cols]).groupby(level="ds").mean().mean().values,atol=1e-10)
        fix,harm,macro = (combined-ref).T
        protect = harm<=1e-9
        joint = protect & (fix>1e-9)
        gains = joint & (combined[:,2]>other+1e-9)
        passed = np.sum([(q[:,0]>r[0]+1e-9)&(q[:,1]<=r[1]+1e-9)&(q[:,2]>v+1e-9) for q,r,v in results],axis=0)
        def best(x,ok):
            return x[ok].max() if ok.any() else np.nan
        rows.append(dict(ds=ds,step=step,policies=len(bits),no_extra_harm=protect.sum(),
                         also_more_fix=joint.sum(),also_beats_F_L_B=gains.sum(),
                         also_replicates=(gains&(passed>=min(3,len(results)))).sum(),
                         best_fix_no_extra_harm=best(fix,protect),best_F1_delta_joint=best(macro,joint),
                         F1_ceiling=combined[:,2].max(),floor_f1_to_beat=other,
                         pick_fix=fix[chosen],pick_harm=harm[chosen],pick_F1=combined[chosen,2],
                         pick_passed=passed[chosen],pick_F1_midrank_pct=100*((macro<macro[chosen]-1e-9).mean()+.5*(abs(macro-macro[chosen])<1e-9).mean())))
    return pd.DataFrame(rows)


def main():
    people = pd.read_csv(HERE/"inner_people.csv.gz")
    plan = pd.read_csv(HERE/"choices.csv")
    assert choose(people).selected.equals(plan.selected)
    selected = plan[plan.selected].set_index(["ds","h"]).arm
    data,fates,pairs,actions,overlap = [pd.concat(v,ignore_index=True) for v in zip(*(load_dataset(ds,selected) for ds in DATA))]
    assert len(data)==112*6*(len(NONPROBE)*len(POINTS)+4) and not data.duplicated(INDEX+["step","arm"]).any()
    data.to_csv(HERE/"people.csv.gz",index=False,float_format="%.12g",compression={"method":"gzip","mtime":0})
    totals,intervals,bounds = [],[],[]
    for step in [*POINTS,0]:
        if step==0:
            v = data[(data.step>600)&data.arm.isin(NONPROBE)].groupby(INDEX+["arm"])[MET].mean().reset_index()
        else:
            v = data[data.step==step]
        vals = {a:g.set_index(INDEX)[MET].sort_index() for a,g in v.groupby("arm")}
        diffs = effects(vals)
        if step in (1200,0):
            bounds.append(ceilings(vals,selected,step))
        for label,u in {**vals,**diffs}.items():
            local = u.groupby(level="ds").mean()
            local.loc["All"] = local.mean()
            totals.append(local.reset_index().assign(step=step,term=label))
        if step in (0,600,1200):
            for label,u in diffs.items():
                intervals.append(describe(u.reset_index(),MET).assign(step=step,term=label))
        if step==0:
            folds = []
            for a in ("E","H"):
                outer = (vals[a]-vals["F"]).groupby(level=["ds","h"]).mean()
                folds.append(outer.assign(arm=a,worst=np.minimum(outer.fix,-outer.harm)).reset_index())
            paired = plan.merge(pd.concat(folds),on=["ds","h","arm"],suffixes=("_in","_out"),validate="1:1")
            paired.to_csv(HERE/"transfer.csv",index=False,float_format="%.10g")
    summary = pd.concat(totals,ignore_index=True)
    pd.concat(bounds).to_csv(HERE/"ceilings.csv",index=False,float_format="%.10g")
    cols = ["ds","step"]
    old = pd.read_csv(TIME/"trajectory.csv")
    for term,other in [("B","MM"),("F","SM"),("L","LS10"),("total","early_M")]:
        here = summary[(summary.term==term)&(summary.step>600)].set_index(cols)[MET].sort_index()
        there = old[(old.name==other)&(old.step>600)].set_index(cols)[MET].sort_index()
        pd.testing.assert_frame_equal(here,there,check_dtype=False,atol=1e-7,rtol=0)
    summary.to_csv(HERE/"scores.csv",index=False,float_format="%.10g")
    pd.concat(intervals).to_csv(HERE/"intervals.csv",index=False,float_format="%.10g")
    retained = aggregate(fates,["arm"],list(fates.columns[5:]))
    retained["keep_fix_pct"] = 100*retained.kept_correct/retained.correct
    retained["keep_harm_pct"] = 100*retained.kept_damage/retained.damage
    retained.to_csv(HERE/"retention.csv",index=False,float_format="%.10g")
    cells = aggregate(overlap,["sign"],["E_only","H_only","either","neither"])
    cells["total"] = cells.iloc[:,2:].sum(1)
    cells.to_csv(HERE/"overlap.csv",index=False,float_format="%.10g")
    agree = aggregate(pairs,["compare","sign"],["initial","same","opposite"])
    again = aggregate(pairs.groupby(["ds","person","late","compare"])[["initial","same","opposite"]].sum().reset_index().assign(sign=0),["compare","sign"],["initial","same","opposite"])
    agree = pd.concat([agree,again])
    agree["repeat_pct"] = 100*(agree.same+agree.opposite)/agree.initial
    agree["direction_pct"] = 100*agree.same/(agree.same+agree.opposite)
    agree.to_csv(HERE/"repeat.csv",index=False,float_format="%.10g")
    act = aggregate(actions,["arm","action"],["fix","harm"])
    act["recall_delta"] = act.fix-act.harm
    native = summary[(summary.step==1200)&summary.term.isin(act.arm)].rename(columns={"term":"arm"})
    by = native.melt(id_vars=["ds","arm"],value_vars=MET[4:],var_name="action",value_name="grouped_F1")
    act.merge(by,on=["ds","arm","action"],validate="1:1").to_csv(HERE/"actions.csv",index=False,float_format="%.10g")
    print(len(data),"paired scores",len(pairs),"agreement rows")
    print(summary[(summary.step==1200)&(summary.ds=="All")].round(4).to_string(index=False))


if __name__=="__main__":
    main()
