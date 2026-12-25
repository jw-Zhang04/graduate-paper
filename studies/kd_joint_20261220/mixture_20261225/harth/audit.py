"""Recount published gate/candidate effects and separate priors from axis conventions."""
from paired_inputs import PAIRS, ARMS, SITES, CASES, HERE, MIX, auc, np, pd, sys, ZipFile, Path, BytesIO
from mix_score import predictions, ACTIONS


def scores(cm):
    true = cm.sum(2)
    tp = cm.diagonal(axis1=1,axis2=2)
    f = 200*tp/(true+cm.sum(1))
    rate = cm/true[:,:,None]
    recall = rate.diagonal(axis1=1,axis2=2)
    uniform = 200*recall/(1+rate.sum(1))
    return np.column_stack([f.mean(1),uniform.mean(1),100*recall.mean(1),100*recall,
                            100*rate[:,0,4],100*rate[:,4,0],f])


def oracle(g,v,y,person):
    """Exact empirical best per-person macro F1 over one common threshold per model."""
    order = g.argsort()
    p,y,v = person[order],y[order],v[order]
    ends = np.r_[np.diff(g[order])!=0,True]
    n = np.bincount(5*p+y).reshape(-1,5)
    # At -infinity everything is walking. Move ties as blocks, count only their endpoints.
    initial = (200*n[:,0]/(n[:,0]+n.sum(1))).sum()
    changes = np.zeros(len(y))
    for i in range(len(n)):
        ix = np.flatnonzero(p==i)
        walk_tp = n[i,0]-(y[ix]==0).cumsum()
        walk_pred = len(ix)-np.arange(1,len(ix)+1)
        changes[ix] = np.diff(200*walk_tp/(n[i,0]+walk_pred),prepend=200*n[i,0]/(n[i,0]+len(ix)))
        for a in range(1,5):
            j = ix[v[ix]==a]
            f = 200*(y[j]==a).cumsum()/(n[i,a]+np.arange(1,len(j)+1))
            changes[j] += np.diff(f,prepend=0.)
    return (initial+max(0.,changes.cumsum()[ends].max()))/(5*len(n))


def frame(table):
    keep = table.groupby("person").action.transform("nunique").eq(5).to_numpy()
    t = table[keep]
    person,who = pd.factorize(t.person,sort=True)
    y = t.action.to_numpy()
    return keep,y,person,who


def prior_effects(cm):
    """Two complementary changes to each person's class frequencies. Keep P(pred|true) fixed."""
    n = cm.sum(2)
    q = n/n.sum(1,keepdims=True)
    rate = cm/n[:,:,None]
    def f1(w):
        np.testing.assert_allclose(w.sum(1),1)
        jt = rate*w[:,:,None]
        return (200*jt.diagonal(axis1=1,axis2=2)/(w+jt.sum(1))).mean(1)
    result = {"observed":f1(q),"equal":f1(np.full_like(q,.2))}
    for a,label in enumerate(ACTIONS):
        non = np.arange(5)!=a
        keep = q.copy()
        keep[:,non] = (1-q[:,a,None])/4
        reset = q.copy()
        reset[:,non] *= .8/(1-q[:,a,None])
        reset[:,a] = .2
        result["keep_"+label] = f1(keep)
        result["reset_"+label] = f1(reset)
    return pd.DataFrame(result)


def measure(sites,inputs,h,seed,arm,records,priors):
    cols = "f1 uniform ba walk run sit stand stairs walk_to_stairs stairs_to_walk fw fr fsi fst fstairs".split()
    for site,(y,p,who) in sites.items():
        ga,va = inputs[site,0]
        gb,vb = inputs[site,1]
        def score(g,v,case=None):
            cm = np.bincount(25*p+5*y+np.where(g,0,v),minlength=25*len(who)).reshape(-1,5,5)
            s=scores(cm)
            if case and not site.endswith("_flip"):
                pr=prior_effects(cm)
                np.testing.assert_allclose(pr[["observed","equal"]],s[:,:2],atol=1e-10)
                priors.append(pr.assign(h=h,seed=seed,arm=arm,site=site,person=who,case=case))
            return s
        aa,ab,ba,bb = score(ga,va,"equal"),score(ga,vb),score(gb,va),score(gb,vb,"walk80")
        change = bb-aa
        v = ((ab-aa)+(bb-ba))/2
        g = ((ba-aa)+(bb-ab))/2
        np.testing.assert_allclose(g+v,change,atol=1e-10)
        records.append(pd.DataFrame(np.column_stack((aa,bb,v[:,[0,1,2,10,11,12,13,14]],g[:,0])),
                       columns=["B_"+c for c in cols]+["W_"+c for c in cols]+
                       "V VF_equal_prior V_BA V_walk V_run V_sit V_stand V_stairs G".split())
                       .assign(h=h,seed=seed,arm=arm,site=site,person=who))


def recount(source):
    def index(name):
        return pd.read_csv(BytesIO(source.read("review/inputs/"+name+".csv.gz")),compression="gzip")
    ford = index("Fordham")
    pd.testing.assert_frame_equal(ford,pd.read_csv(MIX/"external_index.csv.gz"))
    harth = index("HARTH")
    hi,*ht = frame(harth)
    fi,*ft = frame(ford)
    assert len(ht[-1])==17 and len(ft[-1])==18
    sites = {s:ht for s in SITES}
    sites["fordham"]=ft
    records,bounds,priors = [],[],[]
    with np.load(HERE/"gates.npz") as fresh,np.load(MIX/"external_classes.npz") as old:
        for h,seed in PAIRS:
            stem=f"f{h}_{seed}"
            with np.load(BytesIO(source.read(f"margin_full/{stem}.npz"))) as margins:
                for arm in ARMS:
                    inputs={}
                    for c,case in enumerate(CASES):
                        key=case+"_"+arm
                        gates=fresh[stem+"_"+key]
                        for j,site in enumerate(SITES+["fordham"]):
                            if site.endswith("_flip"):
                                code=gates[j,hi]
                                inputs[site,c]=(code>=5,code%5)
                            else:
                                k=site+"_"+key
                                ix=fi if site=="fordham" else hi
                                g,v=margins[k+"_g"][ix],margins[k+"_v"][ix].astype(int)
                                if site=="fordham":
                                    pred=old[f"{h}_{seed}_{key}"][ix]
                                    np.testing.assert_array_equal(np.where(g>=0,0,v),pred)
                                if arm=="P6":
                                    y,p,_=sites[site]
                                    bounds.append([h,seed,site,case,oracle(g,v,y,p)])
                                inputs[site,c]=(g>=0,v)
                    measure(sites,inputs,h,seed,arm,records,priors)
    d=pd.concat(records,ignore_index=True)
    key=["h","seed","site","case"]
    ceiling=pd.DataFrame(bounds,columns=key+["best"])
    check=pd.read_csv(source.open("review/results/ceiling_by_fit.csv")).query("arm=='P6' and site!='both'")
    comp=ceiling.merge(check,on=key,validate="one_to_one")
    assert len(comp)==144
    np.testing.assert_allclose(comp.best_x,comp.best_y,atol=1e-7,rtol=0)
    cutoff=ceiling.pivot(index=["h","seed","site"],columns="case",values="best")
    b=d[d.arm.eq("P6")].groupby(["h","seed","site"])[["B_f1","W_f1"]].mean()
    out=cutoff.join(b)
    out["excess"]=out.W_f1-out.equal
    out.to_csv(HERE/"upper.csv")
    ref=pd.read_csv(source.open("review/results/swap_people.csv.gz"),compression="gzip")
    ref=ref[(ref.rule=="raw")&(ref.metric=="F1")&ref.experiment.str.endswith("_pressure")].copy()
    ref["arm"]=ref.experiment.str.split("_").str[0].replace({"LS":"LS10"})
    joint=d.assign(person=d.person.astype(str)).merge(ref,on=["person","site","arm","h","seed"],validate="one_to_one")
    assert len(joint)==(17*2+18)*120
    np.testing.assert_allclose(joint[["B_f1","W_f1","G","V"]],joint[["aa","bb","gate","candidate"]],rtol=0,atol=1e-7)
    d.to_csv(HERE/"participants.csv.gz",index=False,float_format="%.10g")
    prior=pd.concat(priors,ignore_index=True)
    prior.groupby(["site","arm","case"]).mean(numeric_only=True).drop(columns=["h","seed"]).to_csv(HERE/"prior_summary.csv")
    both=prior[prior.site!="fordham"].groupby(["arm","case","person","h","seed"]).mean(numeric_only=True)
    delta=both.xs("walk80",level="case")-both.xs("equal",level="case")
    delta.to_csv(HERE/"prior_changes.csv.gz",float_format="%.10g")
    print("Verified",len(joint),"paired swaps and",len(comp),"threshold optima")
    return d

def source_ranking():
    """Cross-check the HARTH run/stairs contrast on the original held-out people."""
    rows = []
    for t,h,s,_ in predictions(False,False):
        groups = t.groupby(["ds","person"]).indices
        with np.load(MIX/"runs"/f"f{h}_{s}.npz") as run:
            for arm in ARMS:
                logits = run["equal_"+arm].astype(float)
                gap = logits[:,1]-logits[:,4]
                for (ds,who),ix in groups.items():
                    y = t.action.values[ix]
                    rows.append((ds,who,h,s,arm,auc(gap[ix[y==1]],gap[ix[y==4]])))
    tab = pd.DataFrame(rows,columns="ds person h seed arm auc_rs".split())
    by_fit = tab.pivot(index=["ds","person","h","seed"],columns="arm",values="auc_rs")
    by_person = by_fit.groupby(level=[0,1]).mean()
    assert len(by_person)==112 and by_fit.shape==(112*6,5) and np.isfinite(by_fit).all().all()
    by_person["P6-P3"] = by_person.P6-by_person.P3
    by_person["P6-LS10"] = by_person.P6-by_person.LS10
    by_person.to_csv(HERE/"source_ranking.csv")


def summarize(d):
    d["delta"]=d.W_f1-d.B_f1
    d["du"]=d.W_uniform-d.B_uniform
    d["dba"]=d.W_ba-d.B_ba
    key=["person","h","seed"]
    summary=d.groupby(["site","arm"]).mean(numeric_only=True).drop(columns=["h","seed"])
    summary.to_csv(HERE/"sites.csv")
    print(summary.xs("P6",level=1)[["B_f1","W_f1","delta","V","G","du","dba"]].round(4))
    r=d.set_index(["site","arm"]+key).sort_index()
    estimates=[]
    weights={}
    def contrast(site,term,name,series):
        assert series.notna().all() and series.index.is_unique
        a=series.sort_index().to_numpy().reshape(-1,4,6)
        avg=a.mean((1,2))
        mu=a.mean((0,1))
        rng=np.random.default_rng(1225)
        def count(n):
            return rng.multinomial(n,np.full(n,1/n),size=12000)/n
        if a.shape not in weights:
            weights[a.shape]=[count(n) for n in a.shape]
        u,v,w=weights[a.shape]
        lo,hi=np.quantile(np.einsum("ij,ik,il,jkl->i",u,v,w,a,optimize=True),[.025,.975])
        estimates.append([site,term,name,a.mean(),sum(avg>0),len(avg),sum(a.mean(0).ravel()>0),
                          sum(a.mean((0,2))>0),mu[:3].mean(),mu[3:].mean(),lo,hi])
    for pos in SITES+["fordham","both"]:
        scores=(r.loc["back"]+r.loc["thigh"])/2 if pos=="both" else r.loc[pos]
        for stat in ["B_f1","W_f1","B_uniform","W_uniform","B_ba","W_ba","delta","du"]:
            vals=scores[stat].unstack("arm")
            for ref in ["P3","LS10","Fold","CE"]:
                contrast(pos,stat,"P6-"+ref,vals.P6-vals[ref])
            contrast(pos,stat,"P6",vals.P6)
    for pair,thigh,back in [("native","thigh","back"),("both_back","thigh_flip","back"),
                            ("both_thigh","thigh","back_flip")]:
        diff=r.loc[thigh]-r.loc[back]
        for name in ["V","G","delta","VF_equal_prior","du","V_BA"]:
            vals=diff[name].unstack("arm")
            for arm in ARMS:
                contrast(pair,name,arm,vals[arm])
            for ref in ["P3","LS10","CE"]:
                contrast(pair,name,"P6-"+ref,vals.P6-vals[ref])
    motion = pd.read_csv(HERE/"motion.csv.gz")
    assert len(motion)==len(SITES)*17*len(PAIRS)*len(ARMS)*len(CASES)
    motion.groupby(["site","arm","case"]).mean(numeric_only=True).drop(
        columns=["h","seed","min_class_windows"]).to_csv(HERE/"motion_summary.csv")
    for pos in SITES:
        a=motion.loc[motion.site.eq(pos)].set_index(key+["case","arm"]).sort_index()
        for metric in ["auc_rs","auc_rw","auc_ws","rival_run","correct_run","to_stairs","to_walk"]:
            u=a[metric].unstack(["case","arm"])
            for ref in ["P3","LS10","CE"]:
                contrast(pos,"B_"+metric,"P6-"+ref,u["equal","P6"]-u["equal",ref])
            contrast(pos,"diff_"+metric,"P6",u["walk80","P6"]-u["equal","P6"])
        u=a.loc[a.min_class_windows.ge(20),"auc_rs"].unstack(["case","arm"])
        contrast(pos,"B_auc_rs_20","P6-P3",u["equal","P6"]-u["equal","P3"])
    stats=pd.DataFrame(estimates,columns="setting metric comparison mean winners n pos_replicas pos_folds first second low high".split())
    stats.to_csv(HERE/"paired.csv",index=False)
    print(stats.query("metric=='V'").pivot(index="comparison",columns="setting",values="mean").round(3))


if __name__=="__main__":
    with ZipFile(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/"Downloads/HAR_Mixture_Audit_addce464.zip") as source:
        measured=recount(source)
    summarize(measured)
    source_ranking()
