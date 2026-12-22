"""Pair each frozen student contrast with each trial reference. Do both switches agree?"""
from residual import HERE, DEST, np, pd
from allocation import OUT, VIEWS, tables, FOLDS, SEEDS
from compare import observe, describe, INDEX

TREE = HERE.parent/"transfer"
ARMS = {"tree":OUT, "deep":DEST}


def rms(x):
    return np.sqrt((x*x).sum(2).mean())


def product(x,y):
    return (x*y).sum(2).mean(1)


def block(y,u,z,a,bs):
    g = u*6+y
    wt = 1/np.bincount(g)[g]
    def means(diff):
        return np.stack([np.bincount(g,wt*col) for col in diff.T],1).reshape(-1,6,6)
    def delta(f):
        return means(f(z[a])-np.mean([f(z[b]) for b in bs],axis=0,dtype=float))
    return {"B_score":delta(lambda x:x.astype(float)), "D_top":delta(lambda x:np.eye(6)[x.argmax(1)])}


def stream_f1(train,ids,q,count=18):
    u = np.searchsorted(np.sort(train.person.unique()),train.person.to_numpy()[ids])
    y = train.y.to_numpy()[ids]
    wt = 1/np.bincount(ids)[ids]
    cm = np.bincount(36*u+6*y+q.argmax(1),wt,minlength=count*36).reshape(count,6,6)
    np.testing.assert_allclose(cm.sum(),len(train),atol=1e-8)
    return (200*np.diagonal(cm,axis1=1,axis2=2)/(cm.sum(1)+cm.sum(2))).mean()


def compare():
    d,test = tables("MOT")
    rows,cells,quality,actions = [],[],[],[]
    with np.load(TREE/"MOT.npz") as tree,np.load(HERE/"MOT.npz") as deep,np.load(TREE/"control_refs.npz") as hard:
        for h in FOLDS:
            train = d[d.fold!=h].reset_index(drop=True)
            trial = d[(d.fold==h)&(d.view!="other")]
            t = test[test.fold==h]
            keep = (t.person!=1).to_numpy()
            held = t[keep]
            who,u = np.unique(held.person,return_inverse=True)
            y = held.y.to_numpy()
            dev = {name:observe.offset(trial,f,"original",h,True,6,1) for name,f in [("tree",tree),("deep",deep)]}
            for s in SEEDS:
                key = f"fold{h}_{s}"
                with np.load(VIEWS/"MOT"/(key+".npz")) as old, np.load(DEST/"MOT"/(key+".npz")) as new:
                    ids = old["ids"]
                    np.testing.assert_array_equal(ids,new["ids"])
                    quality.append([h,s,stream_f1(train,ids,old["q_syncE"]),stream_f1(train,ids,new["q_E"])])
                scale = {r:pd.read_csv(folder/"MOT"/(key+".csv")) for r,folder in ARMS.items()}
                predictions = {}
                for name,folder in ARMS.items():
                    z,rs = observe.predictions(folder,"MOT",key)
                    z = {a:v[keep] for a,v in z.items()}
                    assert len(rs)==6
                    predictions[name] = {"E-P":block(y,u,z,"E",["P"]), "V-R":block(y,u,z,"V",rs)}
                for pair in ("V-R","E-P"):
                    b = {r:observe.combine(dev[r],scale[r],pair=="V-R") for r in ARMS}
                    b["CE"] = hard[key]
                    unit = {r:x/rms(x) for r,x in b.items()}
                    for field in ("B_score","D_top"):
                        m = {r:values[pair][field] for r,values in predictions.items()}
                        centered = {r:x-x.mean(2,keepdims=True) for r,x in m.items()}
                        centered = {r:x-x.mean(0,keepdims=True) for r,x in centered.items()}
                        direction = {r:x/rms(x) for r,x in centered.items()}
                        cross = {}
                        for student in m:
                            for ref in b:
                                raw = product(m[student],b[ref])
                                score = product(m[student],unit[ref])
                                cos = product(direction[student],unit[ref])
                                np.testing.assert_allclose(cos.mean()*rms(centered[student]),score.mean(),atol=1e-12)
                                assert abs(cos.mean())<=1+1e-12
                                cross[student,ref] = cos
                                for j,p in enumerate(who):
                                    rows.append([pair,field,student,ref,h,p,s,raw[j],score[j],cos[j]])
                        avg = (cross["tree","tree"]-cross["tree","deep"]+cross["deep","deep"]-cross["deep","tree"])/2
                        diff = product(unit["tree"]-unit["deep"],direction["tree"]-direction["deep"])/2
                        np.testing.assert_allclose(avg,diff,atol=1e-12)
                        # Post hoc: distinguish action magnitudes from directions within actions.
                        a,b0 = unit["tree"],unit["deep"]
                        x,y0 = [np.sqrt((z*z).sum(2).mean(0))[None,:,None] for z in (a,b0)]
                        assert x.min()>0 and y0.min()>0
                        scale_part = (x-y0)*(a/x+b0/y0)/2
                        angle_part = (x+y0)*(a/x-b0/y0)/2
                        np.testing.assert_allclose(scale_part+angle_part,a-b0,atol=1e-12)
                        for name,sign in [("tree",1),("deep",-1)]:
                            weights = sign*direction[name]
                            v1,v2 = [(part*weights).sum((0,2))/(len(who)*6) for part in (scale_part,angle_part)]
                            for label in range(6):
                                actions.append([pair,field,h,s,len(who),name,label,v1[label],v2[label]])
                        cells.append([pair,field,h,s,*[rms(x) for x in b.values()],*[rms(x) for x in centered.values()],
                                      product(unit["tree"],unit["deep"]).mean(),
                                      product(direction["tree"],direction["deep"]).mean(),avg.mean()])
    scores = pd.DataFrame(rows,columns=["pair","field","student","ref",*INDEX,"raw","scaled","cosine"])
    keys = ["pair",*INDEX]
    for name,folder in [("tree",TREE),("deep",HERE)]:
        old = pd.read_csv(folder/"alignment.csv").query("source=='trial23' and version=='original' and panel=='MOT'")
        old = old.set_index(keys).sort_index()
        for metric in ["B_score","D_top"]:
            new = scores.query("student==@name and ref==@name and field==@metric").set_index(keys).sort_index()
            pd.testing.assert_index_equal(new.index,old.index)
            np.testing.assert_allclose(new.raw,old[metric],atol=1e-11)
    stats = []
    for (pair,field),tab in scores.groupby(["pair","field"]):
        mat = tab.set_index(["student","ref",*INDEX]).sort_index()[["raw","scaled","cosine"]]
        rows = {}
        for name,other in [("tree","deep"),("deep","tree")]:
            for ref in ["tree","deep","CE"]:
                rows[name,ref] = mat.loc[name,ref]
            rows[name,"own-other"] = rows[name,name]-rows[name,other]
            rows[name,"own-CE"] = rows[name,name]-rows[name,"CE"]
        rows["average","own-other"] = (rows["tree","own-other"]+rows["deep","own-other"])/2
        for (student,ref),frame in rows.items():
            for metric,x in frame.items():
                stats.append(describe(x,pair=pair,field=field,student=student,ref=ref,metric=metric))
    out = pd.DataFrame(stats)
    scores.to_csv(HERE/"swap_people.csv",index=False)
    pd.DataFrame(cells,columns=("pair field h seed tree_b deep_b CE_b tree_c deep_c cos_b cos_c gap").split()).to_csv(
        HERE/"swap_cells.csv",index=False)
    act = pd.DataFrame(actions,columns="pair field h seed people student y scale angle".split())
    w = act.people/23/len(SEEDS)
    total = ((act.scale+act.angle)*w).groupby([act.pair,act.field,act.student]).sum()
    check = out.query("metric=='cosine' and ref=='own-other' and student!='average'").set_index(
        ["pair","field","student"])["mean"]
    np.testing.assert_allclose(total.sort_index(),check.sort_index(),atol=1e-12)
    act.to_csv(HERE/"swap_action.csv",index=False)
    out.to_csv(HERE/"swap_summary.csv",index=False)
    q = pd.DataFrame(quality,columns=["h","seed","tree","deep"])
    q.to_csv(HERE/"sync_quality.csv",index=False)
    print(q.groupby("h")[["tree","deep"]].mean().round(3))
    print(out.query("metric=='cosine' and ref=='own-other'")[
        ["pair","field","student","mean","low","high","up","folds_up","seeds_up"]].round(4).to_string(index=False))


if __name__=="__main__":
    compare()
