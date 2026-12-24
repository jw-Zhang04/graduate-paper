"""Audit the predeclared four cells and benchmarks using only saved test predictions."""
from pathlib import Path
from contextlib import ExitStack
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
X = HERE.parent
G = X.parent
sys.path.insert(0, str(G))
from readouts import evaluation, INDEX, ACTIONS, LABELS, DATA, M, P, SEEDS, weights
from projection.analyze import ref, read_logits
from independent_20261222.actions import split_edges

R, S = "Residual", "Shrink"
MAIN = [R, "P2", "Signal"]
BASE = ["CE", "LS05", "LS10", "KD25", "KD50", "DKD25", "DKD50", "DIST"]
SCORES = ["F1", "acc", "move", "fix", "harm", "ce_move", "ce_fix", "ce_harm",
          "fix_both_wrong", "harm_both_right", "restore_ce", "lose_ls", *ACTIONS[:5]]
PAIR = ["budget", "eq_fix", "eq_harm", "eq_acc", "ce_budget", "ce_eq_acc",
        "unique_a", "unique_b", "joint_delta"]


def cells(ds, old, *, scores=False):
    """Old split is a sensitivity check with CE and full KD50 already on disk."""
    frame = evaluation(ds,not old)
    k = len(LABELS[ds].split())
    with ExitStack() as stack:
        def open_at(path):
            return stack.enter_context(np.load(path))
        primary = open_at((P if old else M)/f"{ds}.npz")
        crossed = open_at(X/(("old_" if old else "")+ds+".npz"))
        if old:
            z = (read_logits(P.parent/"correction/AICOS.npz",("CE","E"),frame) if ds=="AICOS"
                 else ref.predictions(frame,ds))
        else:
            added = open_at(HERE/f"{ds}.npz")
            group = open_at(G/f"{ds}.npz")
            audit = pd.read_csv(HERE/f"{ds}_training.csv")
            assert len(audit)==24*2*(k-2) and audit.replay.sum()==4*2*(k-2)
            assert audit[["mean_err","fold_err"]].max().max()<1e-7
        for h,t in frame.groupby("fold"):
            for i,seed in enumerate(SEEDS):
                stem = f"fold{h}_{seed}_"
                logits = {a:primary[stem+a] for a in ("LS10","P2","Fold")}
                logits.update({a:crossed[stem+a] for a in (R,S)})
                if old:
                    logits.update(Signal=crossed[stem+"Signal"], CE=z["CE"][i,t.index],
                                  KD50=z["E"][i,t.index])
                else:
                    logits["Signal"] = group[stem+"SignalFull" if stem+"SignalFull" in group else stem+"Signal"]
                    logits.update({a:added[stem+a] for a in BASE if a!="LS10"})
                    for a in (R,S):
                        for j in range(1,k-1):
                            logits[a+str(j)] = added[stem+a+str(j)]
                assert all(v.shape==(len(t),k) and np.isfinite(v).all() for v in logits.values())
                yield t,seed,logits if scores else {a:v.argmax(1) for a,v in logits.items()}


def metrics(y,p,ls,ce,names):
    k = len(names)
    matrix = np.bincount(y*k+p,minlength=k*k).reshape(k,k)
    count = matrix.sum(0)+matrix.sum(1)
    assert matrix.sum(1).min()>0
    f1 = 200*matrix.diagonal()/count
    by = dict(zip(names,f1))
    if "stairs" not in names:
        pair = [names.index("up"),names.index("down")]
        by["stairs"] = 200*matrix[np.ix_(pair,pair)].sum()/count[pair].sum()
    right, lr, cr = p==y, ls==y, ce==y
    events = [right,p!=ls,~lr&right,lr&~right,p!=ce,~cr&right,cr&~right,
              ~lr&~cr&right,lr&cr&~right,~lr&cr&right,lr&~cr&~right]
    return np.r_[f1.mean(),100*np.mean(events,axis=1),[by[a] for a in ACTIONS[:5]]]


def match(a,b,pa,pb,y,ls):
    # Randomly thin the larger set of switches to the smaller size for each person/seed.
    def change(offset):
        ma,mb = a[offset],b[offset]
        m = min(ma,mb)
        df,dh = m*(a[offset+1:offset+3]/ma-b[offset+1:offset+3]/mb) if m else (0.,0.)
        return m,df,dh,df-dh
    m,df,dh,gain = change(2)
    mc,_,_,cgain = change(5)
    joint = (pa!=ls)&(pb!=ls)
    diff = (pa==y).astype(int)-(pb==y)
    ua = 100*np.mean(diff*(pb==ls))
    ub = -100*np.mean(diff*(pa==ls))
    dj = 100*np.mean(diff*joint)
    assert abs(ua-ub+dj-(a[1]-b[1]))<1e-9
    return np.array([m,df,dh,gain,mc,cgain,ua,ub,dj])


def rows(ds, old):
    names = LABELS[ds].split()
    levels, comparisons = [], []
    for t,seed,preds in cells(ds,old):
        h = t.fold.iat[0]
        for person,ix in t.groupby("person").indices.items():
            key = [ds,h,person,seed]
            y = t.y.values[ix]
            p = {a:v[ix] for a,v in preds.items()}
            values = {a:metrics(y,v,p["LS10"],p["CE"],names) for a,v in p.items()}
            for a,v in values.items():
                levels.append([*key,a,*v])
            def pair(a,b):
                x,yb = values[a],values[b]
                return np.r_[x-yb,match(x,yb,p[a],p[b],y,p["LS10"])]
            for a in MAIN:
                for b in BASE+[S,"Fold"]:
                    if b in values:
                        comparisons.append([*key,a+"-"+b,*pair(a,b)])
            for a in BASE+["Fold",S]:
                if a in values and a!="LS10":
                    comparisons.append([*key,a+"-LS10",*pair(a,"LS10")])
            for a in ("P2","Signal"):
                comparisons.append([*key,R+"-"+a,*pair(R,a)])
            if old:
                continue
            js = [str(j) for j in range(1,len(names)-1)]
            placebo = np.mean([pair(R+j,S+j) for j in js],axis=0)
            delta = pair(R,S)-placebo
            comparisons.append([*key,"permuted_gap",*placebo])
            comparisons.append([*key,"interaction",*delta])
            for a in (R,S):
                vals = [values[a+j] for j in js]
                levels.append([*key,a+"_perm",*np.mean(vals,axis=0)])
                comparisons.append([*key,a+"_original_gain",*np.mean([pair(a,a+j) for j in js],axis=0)])
    return (pd.DataFrame(levels,columns=INDEX+["arm"]+SCORES),
            pd.DataFrame(comparisons,columns=INDEX+["contrast"]+SCORES+PAIR))

def validate(t,d,old):
    key = INDEX+["arm"]
    assert not t.duplicated(key).any() and not d.duplicated(INDEX+["contrast"]).any()
    assert len(t.groupby(INDEX))==112*6 and d.groupby("contrast").size().eq(112*6).all()
    assert np.isfinite(t[SCORES]).all().all() and np.isfinite(d[SCORES+PAIR]).all().all()
    for prefix,ref_arm in (("","LS10"),("ce_","CE")):
        acc = t[t.arm==ref_arm].set_index(INDEX).acc
        np.testing.assert_allclose(t.acc-acc.reindex(pd.MultiIndex.from_frame(t[INDEX])).to_numpy(),
                                   t[prefix+"fix"]-t[prefix+"harm"],atol=1e-10)
    np.testing.assert_allclose(t.fix,t.fix_both_wrong+t.restore_ce,atol=1e-10)
    np.testing.assert_allclose(t.harm,t.harm_both_right+t.lose_ls,atol=1e-10)
    np.testing.assert_allclose(d.acc,d.fix-d.harm,atol=1e-10)
    np.testing.assert_allclose(d.eq_acc,d.eq_fix-d.eq_harm,atol=1e-10)
    saved = pd.read_csv(X/("old_people.csv.gz" if old else "new_people.csv.gz"))
    shared = ["F1","acc","move","fix","harm",*ACTIONS[:5]]
    common = t[t.arm.isin([R,S,"LS10","Signal","P2","Fold"])].set_index(key)[shared].sort_index()
    np.testing.assert_allclose(common,saved.set_index(key).loc[common.index,shared],rtol=0,atol=1e-7)
    if old:
        earlier = pd.read_csv(P/"people.csv.gz").rename(columns=dict(panel="ds"))
        earlier["arm"] = earlier.arm.replace({"E":"KD50"})
        here = t[t.arm.isin(["CE","KD50"])].set_index(key).F1.sort_index()
        np.testing.assert_allclose(here,earlier.set_index(key).loc[here.index,"F1"],rtol=0,atol=1e-7)
    else:
        lookup = {a:v.set_index(INDEX)[SCORES].sort_index() for a,v in d.groupby("contrast")}
        np.testing.assert_allclose(lookup["interaction"],lookup[R+"_original_gain"]-lookup[S+"_original_gain"],
                                   atol=1e-10)


def summarize(d):
    # Resample the same seed indices across all folds within a dataset, as in the parent study.
    keys = SCORES+PAIR
    tables = []
    for name,t in d.groupby("contrast"):
        people,folds,seeds,blocks,fd,pd_ = [],[],[],[],[],[]
        for ds,a in t.groupby("ds"):
            a = a.sort_values(["h","person","seed"])
            counts = a.groupby("h").person.nunique().to_numpy()
            assert np.array_equal(a.seed.to_numpy().reshape(-1,6),np.tile(SEEDS,(counts.sum(),1)))
            v = a[keys].to_numpy().reshape(-1,6,len(keys))
            u = a.groupby(["h","seed"])[keys].mean().to_numpy()
            fd.append(weights(ds,counts)@u)
            rng = np.random.default_rng([20261224,35,DATA.index(ds)])
            n = len(v)
            wu = rng.multinomial(n,np.full(n,1/n),size=12000)/n
            ws = rng.multinomial(6,[1/6]*6,size=12000)/6
            pd_.append(np.einsum("ij,ijm->im",ws,(wu@v.reshape(n,-1)).reshape(-1,6,len(keys))))
            people.extend(v.mean(1))
            seeds.extend(v.mean(0))
            folds.extend(u.reshape(4,6,-1).mean(1))
            blocks.append(v.mean((0,1)))
        interval = lambda x: np.quantile(np.mean(x,axis=0),[.025,.975],axis=0)
        fl,fh = interval(fd)
        pl,ph = interval(pd_)
        blocks = np.asarray(blocks)
        leave = (blocks.sum(0)-blocks)/3
        r = pd.DataFrame(dict(contrast=name,metric=keys,delta=blocks.mean(0),fold_low=fl,fold_high=fh,
                              person_low=pl,person_high=ph,omit_min=leave.min(0),omit_max=leave.max(0)))
        for label,arr in zip(["people","folds","ds_seeds","datasets"],[people,folds,seeds,blocks]):
            r[label+"_up"] = (np.asarray(arr)>1e-9).sum(0)
            r[label+"_down"] = (np.asarray(arr)<-1e-9).sum(0)
        tables.append(r)
    return pd.concat(tables,ignore_index=True)


def intervention():
    # The average squared displacement over nonzero cyclic shifts is 2m/(m-1)
    # times the energy centered over m wrong classes. The mean itself stays fixed.
    stats = []
    for ds in DATA:
        cols = ["h","seed"]
        x = pd.read_csv(X/f"{ds}_training.csv").set_index(cols)
        a = pd.read_csv(M/f"{ds}_audit.csv").set_index(cols)
        trials = pd.read_csv(HERE/f"{ds}_training.csv")
        mean_energy = (a.between*x.alpha)**2
        m = len(LABELS[ds].split())-1
        for arm,v in trials.groupby("arm"):
            assert v.groupby(cols).size().eq(m-1).all()
            rival = (v.assign(sq=v.mean_change**2).groupby(cols).sq.mean()*(m-1)/(2*m))
            assert (rival < mean_energy+1e-8).all()
            stats.append(dict(ds=ds,arm=arm,mean_rms=np.sqrt(mean_energy.mean()),
                              wrong_share=rival.mean()/mean_energy.mean(),
                              mean_change=np.sqrt((v.mean_change**2).mean()),
                              label_change=np.sqrt((v.label_change**2).mean()),
                              rms_before=np.sqrt((v.rms_before**2).mean()),
                              rms_after=np.sqrt((v.rms_after**2).mean()),
                              max_mean_error=v.mean_err.max(),max_fold_error=v.fold_err.max()))
    pd.DataFrame(stats).to_csv(HERE/"intervention.csv",index=False,float_format="%.10g")


def switch_parts(t,z,names):
    """Mix the decision to move away from LS10 and the best alternative at test time."""
    k = len(names)
    stairs = [j for j,a in enumerate(names) if a in ("up","down","stairs")]
    ls = z["LS10"].argmax(1)
    rows = []
    for j in range(k-1):
        a,b = (v+str(j) if j else v for v in (R,S))
        predictions = {}
        for slot in (a,b):
            v = z[slot].copy()
            v[np.arange(len(ls)),ls] = -np.inf
            for rule in (a,b):
                predictions[rule,slot] = np.where(z[rule].argmax(1)!=ls,v.argmax(1),ls)
            np.testing.assert_array_equal(predictions[slot,slot],z[slot].argmax(1))
        for ix in t.groupby("person").indices.values():
            y = t.y.values[ix]
            def f(rule,slot):
                cm = np.bincount(k*y+predictions[rule,slot][ix],minlength=k*k).reshape(k,k)
                d = cm.sum(1)+cm.sum(0)
                return 200*np.array([(cm.diagonal()/d).mean(),cm[np.ix_(stairs,stairs)].sum()/d[stairs].sum()])
            aa,bb = f(a,a),f(b,b)
            gap = aa-bb
            window = (gap+f(a,b)-f(b,a))/2
            rows.append([j,*gap,*window,*(gap-window)])
    return rows


def mistakes(diffs):
    """Attribute native F1 before merging directions. Stairs -> stairs is a direction error."""
    rows,switches = [],[]
    for ds in DATA:
        names = LABELS[ds].split()
        k = len(names)
        labels = ["stairs" if a in ("up","down") else a for a in names]
        same_action = np.equal.outer(labels,labels)
        blocks = {}
        for t,_,z in cells(ds,False,scores=True):
            switches.extend([[ds,*v] for v in switch_parts(t,z,names)])
            preds = {a:v.argmax(1) for a,v in z.items()}
            for ix in t.groupby("person").indices.values():
                y = t.y.values[ix]
                denominators = (same_action @ np.bincount(y,minlength=k))[:,None]
                def compare(a,b):
                    ma,mb,main,alt = split_edges(y,preds[a][ix],preds[b][ix],k)
                    return np.stack([main,alt,100*(ma-mb)/denominators])
                values = {R+"-"+a:compare(R,a) for a in BASE+[S]}
                for a in (R,S):
                    values[a+"_original_gain"] = np.mean([compare(a,a+str(j)) for j in range(1,k-1)],0)
                values["interaction"] = values[R+"_original_gain"]-values[S+"_original_gain"]
                for key,value in values.items():
                    blocks.setdefault(key,[]).append(value)
        targets = diffs[diffs.ds==ds].set_index("contrast").F1
        for key,v in blocks.items():
            main,alt,rate = np.mean(v,axis=0)
            np.testing.assert_allclose([main.sum(),alt.sum()],targets.loc[key],atol=1e-10,rtol=0)
            for i,j in zip(*np.where(~np.eye(k,dtype=bool))):
                rows.append((ds,key,labels[i],labels[j],main[i,j],alt[i,j],rate[i,j]))
    cols = ["ds","contrast","truth","prediction","F1_credit","F1_midpoint","error_pp"]
    t = pd.DataFrame(rows,columns=cols).groupby(cols[:4]).sum().reset_index()
    t.to_csv(HERE/"mistakes.csv",index=False,float_format="%.10g")
    cols = ["ds","shift","F1","stairs","F1_window","stairs_window","F1_alternative","stairs_alternative"]
    u = pd.DataFrame(switches,columns=cols).groupby(["ds","shift"]).mean()
    actual = u.xs(0,level="shift")
    perm = u.drop(0,level="shift").groupby("ds").mean()
    for name,m in [(R+"-"+S,actual),("permuted_gap",perm),("interaction",actual-perm)]:
        expected = diffs[diffs.contrast==name].set_index("ds").loc[m.index,["F1","stairs"]]
        np.testing.assert_allclose(m[["F1","stairs"]],expected,atol=1e-10,rtol=0)
    u.to_csv(HERE/"switch.csv",float_format="%.10g")


def report(old):
    t,d = [pd.concat(x,ignore_index=True) for x in zip(*(rows(ds,old) for ds in DATA))]
    validate(t,d,old)
    mode = "old" if old else "new"
    def rates(a):
        for pref in ["","ce_"]:
            a[pref+"net_per_100_changes"] = 100*(a[pref+"fix"]-a[pref+"harm"])/a[pref+"move"].replace(0,np.nan)
        return a
    by = t.groupby(["arm","ds"])[SCORES].mean().reset_index()
    # WISDM has three nonzero shifts. Never average a fourth shift over only three datasets as All.
    shared = by.groupby("arm").size().loc[lambda z:z==4].index
    avg = by[by.arm.isin(shared)].groupby("arm")[SCORES].mean().reset_index().assign(ds="All")
    levels = rates(pd.concat([avg,by],ignore_index=True))
    diffs = d.groupby(["contrast","ds"])[SCORES+PAIR].mean().reset_index()
    r = summarize(d)
    if not old:
        intervention()
        mistakes(diffs)
        t.to_csv(HERE/"people.csv.gz",index=False,float_format="%.11g",compression={"method":"gzip","mtime":0})
    for filename,data in [("levels",levels),("datasets",diffs),("contrasts",r)]:
        data.to_csv(HERE/f"{mode}_{filename}.csv",index=False,float_format="%.10g")
    print(mode,levels[levels.ds=="All"].iloc[:,:10].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    for mode in sys.argv[1:] or ["old","new"]:
        assert mode in ["old","new"]
        report(mode=="old")
