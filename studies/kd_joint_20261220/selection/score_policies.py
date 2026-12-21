"""Verify held-out logits, score frozen choices and account for paired decisions."""
import numpy as np
import pandas as pd
from scipy.special import log_softmax

from cohorts import DS, FOLDS, OUT, REVIEW, ce, teacher_dir, steps
from menu import MENUS, FIXED, ROUTES
from objective import normalized, split_kl

ID = ["h","person","seed"]
PAIRS = """teacher-baseline teacher-without_E teacher-CE teacher-D1 mix-baseline forced-baseline mix-forced
           PG2-E2 PG2-H2 PG2-CE PG2-G2 PH2-E2 C2-E2 U2-G2 E2-U2
           E2-H2 E2-CE D1-CE E1-H1 E1-CE U1-H1 E1-U1
           E_PG-PG2 E2-PG_E PG_E-PG2 E2-E_PG E_PG-PG_E
           U_G-G2 U2-G_U G_U-G2 U2-U_G U_G-G_U""".split()


def trace(y, ref, weights, e, pg, kl):
    """Restore E from PG. Attribute the same-window KL gain and the changed decisions."""
    fixed = e==pg
    gain = (e==y)&(pg!=y)
    harm = (pg==y)&(e!=y)
    other = ~(fixed|gain|harm)
    assert np.all(fixed.astype(int)+gain+harm+other==1)
    d = (kl["PG2"]-kl["E2"])*weights/weights.sum()
    for name,ix in zip(("same","corrected","introduced","both_wrong"), (fixed,gain,harm,other)):
        yield name,ix.sum(),d[ix].sum(),((ref==e)&ix).sum(),((ref==pg)&ix).sum(),((ref==y)&ix).sum()


def check_anchors(ds, rows):
    if ds=="KU":
        return
    if ds=="MOT":
        old = pd.read_csv(REVIEW/"MOT_scores.csv.gz").query("view=='other'")
    else:
        old = pd.read_csv(REVIEW/"acc_only/scores.csv.gz")
    tags = {"CE":"CE","H50":"H2","E50":"E2","G50":"G2","U50":"U2","P50":"PH2",
            "Q50":"PG2","C50":"C2"}
    ref = old[old.arm.isin(tags)].rename(columns={"fold":"h"}).copy()
    ref.arm = ref.arm.map(tags)
    key = ID+["arm"]
    current = rows.set_index(key).loc[ref.set_index(key).index]
    np.testing.assert_allclose(current[["F1","acc","NLL"]], ref[["F1","acc","NLL"]], atol=2e-6, rtol=0)
    print(ds, "matched", len(current), "previous person/seed results")


def audit(ds):
    root = OUT/ds
    table = pd.concat([pd.read_csv(root/"outer.csv.gz"),pd.read_csv(root/"route/route.csv.gz")],ignore_index=True)
    choices = pd.read_csv(root/"choices.csv")
    test = pd.read_csv(root/"evaluation.csv.gz")
    check_anchors(ds, table[table.v>=0])
    actual = table[table.v>=0].set_index(ID+["arm"])
    assert actual.index.is_unique
    details, switches, comparisons, levels, actions, events = [], [], [], [], [], []
    metric = ["F1","NLL","acc"]
    if ds=="WISDM":
        with np.load(root/"ref_acc.npz") as archive:
            valid = archive["valid"]
            ref = archive["reference"]
        assert len(valid)==len(test) and np.isnan(ref[~valid]).all()
        ref[valid] = normalized(ref[valid])
    else:
        assert (test.paired_row>=0).all()
        with np.load(teacher_dir(ds)/"targets.npz") as archive:
            ref = normalized(archive["reference"][test.paired_row])
        valid = np.ones(len(test),dtype=bool)
    for h in FOLDS:
        ix = test[test.fold==h].reset_index(drop=True)
        known, teacher = valid[test.fold==h], ref[test.fold==h]
        pick = choices[choices.h==h].set_index("policy")
        who = pick.arm.to_dict()
        candidates = set(FIXED)|set(ROUTES)|set(who.values())
        assert set(who)==set(MENUS)
        assert set(table.loc[table.h==h,"arm"])==candidates
        assert table.loc[table.h==h,"step"].eq(steps(ds,h)).all()
        k = ix.y.nunique()
        count = len(ix)
        for seed in ce.SEEDS:
            pred = {}
            for folder in (root, root/"route"):
                with np.load(folder/f"fold{h}_{seed}/scores.npz") as z:
                    assert not set(pred).intersection(z.files)
                    pred.update({arm:z[arm].astype(float) for arm in z.files})
            assert set(pred)==candidates
            for a in candidates:
                assert pred[a].shape==(count,k)
            for u, g in ix.groupby("person"):
                y = g.y.to_numpy()
                j = np.arange(len(y)), y
                use = known[g.index]
                truth = y[use]
                assert len(np.unique(truth))==k
                weights = 1/np.bincount(truth)[truth]
                q = teacher[g.index][use]
                local, window_kl = {}, {}
                for a, all_z in pred.items():
                    z = all_z[g.index]
                    p = z.argmax(1)
                    tp = np.bincount(y[y==p],minlength=k)
                    per_action = 200*tp/(np.bincount(y,minlength=k)+np.bincount(p,minlength=k))
                    f1 = per_action.mean()
                    nll = -log_softmax(z,axis=1)[j].mean()
                    acc = 100*(p==y).mean()
                    row = actual.loc[(h,u,seed,a)]
                    assert row.n == len(y) and row.v==h
                    np.testing.assert_allclose([f1,nll,acc],row[metric],atol=1e-9,rtol=0)
                    full,_,r = split_kl(q,log_softmax(z[use]/2,axis=1),truth)
                    kl, residual = np.average([full,r],weights=weights,axis=1)
                    if a in ("E2","PG2"):
                        window_kl[a] = full
                    local[a] = (p, f1, nll, acc, kl, residual, per_action)
                seq = list(trace(truth,q.argmax(1),weights,local["E2"][0][use],local["PG2"][0][use],window_kl))
                np.testing.assert_allclose(sum(row[2] for row in seq),local["PG2"][4]-local["E2"][4],atol=1e-10)
                events.extend([ds,h,u,seed,*row] for row in seq)
                for policy, arm in who.items():
                    local[policy] = local[arm]
                for name in [*FIXED,*MENUS,*ROUTES]:
                    details.append([ds,h,u,seed,name,who.get(name,name),*local[name][1:-1]])
                for a,b in [("teacher","baseline"),("teacher","without_E"),("mix","baseline"),
                            ("forced","baseline"),("PG2","E2"),("PG2","CE")]:
                    now = local[a][0] == y
                    old = local[b][0] == y
                    corrected, introduced = (now & ~old).sum(), (old & ~now).sum()
                    np.testing.assert_allclose(local[a][3]-local[b][3],100*(corrected-introduced)/len(g),atol=1e-10)
                    switches.append([ds,h,u,seed,a+"-"+b,len(y),corrected,introduced,corrected-introduced])
                    diffs = local[a][-1]-local[b][-1]
                    np.testing.assert_allclose(diffs.mean(),local[a][1]-local[b][1],atol=1e-10)
                    for action,delta in enumerate(diffs):
                        actions.append([ds,h,u,seed,a+"-"+b,action,delta])
                if seed==ce.SEEDS[0]:
                    p = q.argmax(1)
                    tp = np.bincount(truth[p==truth], minlength=k)
                    f1 = (200*tp/(np.bincount(truth,minlength=k)+np.bincount(p,minlength=k))).mean()
                    comparisons.append((ds,h,u,len(y),len(truth),f1,100*(p==truth).mean()))
        for policy, a in who.items():
            arm_rows = table[(table.h==h)&(table.arm==a)]
            train = arm_rows[arm_rows.v==-1]
            ev = arm_rows[arm_rows.v==h]
            levels.append([ds,h,policy,a,ix.person.nunique(),pick.at[policy,"F1"],pick.at[policy,"lead"],
                           train.F1.mean(),train.NLL.mean(),ev.F1.mean(),ev.NLL.mean()])
    assert len(actual)==sum(test[test.fold==h].person.nunique()*len(ce.SEEDS)*
                            table[table.h==h].arm.nunique() for h in FOLDS)
    return details,switches,comparisons,levels,actions,events


def paired(ds, df):
    # Shared participant and seed multiplicities for every comparison within a dataset.
    rng = np.random.default_rng(22122026)
    def sample(n):
        return rng.multinomial(n,np.full(n,1/n),size=25000)/n
    f = df.pivot(index=ID,columns="name",values="F1").sort_index()
    folds = f.index.get_level_values("h").to_numpy().reshape(-1,6)[:,0]
    assert f.notna().all().all() and set(f.index.get_level_values("seed"))==set(ce.SEEDS)
    n = len(folds)
    w, s = sample(n), sample(6)
    diff = {}
    for pair in PAIRS:
        a,b = pair.split("-")
        diff[pair] = (f[a]-f[b]).to_numpy().reshape(n,6)
    for prefix,a,b,c,d in (("","PG2","E_PG","PG_E","E2"),("group_","G2","U_G","G_U","U2")):
        enc = diff[prefix+"encoder"] = (diff[b+"-"+a]+diff[d+"-"+c])/2
        head = diff[prefix+"head"] = (diff[c+"-"+a]+diff[d+"-"+b])/2
        diff[prefix+"interaction"] = diff[d+"-"+c]-diff[b+"-"+a]
        np.testing.assert_allclose(enc+head,(f[d]-f[a]).to_numpy().reshape(n,6),atol=1e-10)
        np.testing.assert_allclose(enc-head,diff[b+"-"+c],atol=1e-10)
    for name,x in diff.items():
        by_user = x.mean(1)
        by_fold = np.array([x[folds==h].mean() for h in FOLDS])
        by_seed = x.mean(0)
        lo,hi = np.percentile(((w@x)*s).sum(1),[2.5,97.5])
        yield [ds,name,x.mean(),lo,hi,n,(by_user>1e-10).sum(),(by_user< -1e-10).sum(),
               (by_fold>1e-10).sum(),(by_seed>1e-10).sum(),*by_fold,*by_seed]


def main():
    results = [audit(ds) for ds in DS]
    all_rows,changes,refs,picks,actions,events = [sum(items,[]) for items in zip(*results)]
    details = pd.DataFrame(all_rows,columns="ds h person seed name arm F1 NLL acc KL residual".split())
    details.to_csv(OUT/"per_person.csv.gz",index=False)
    levels = details.groupby(["ds","name"])[["F1","NLL","acc","KL","residual"]].mean()
    levels.to_csv(OUT/"levels.csv")
    pd.DataFrame(refs,columns="ds h person n paired ref_F1 ref_acc".split()).to_csv(OUT/"teachers.csv",index=False)
    pd.DataFrame(actions,columns="ds h person seed contrast y delta".split()).to_csv(
        OUT/"act_changes.csv.gz",index=False)
    pd.DataFrame(events,columns="ds h person seed event n KL_gain agrees_E agrees_PG ref_correct".split()).to_csv(
        OUT/"imitation.csv.gz",index=False)
    pd.DataFrame(changes,columns="ds h person seed contrast n corrected introduced net".split()).to_csv(
        OUT/"changes.csv.gz",index=False)
    pd.DataFrame(picks,columns="ds h policy choice users inner_F1 lead train_F1 train_NLL F1 NLL".split()).to_csv(
        OUT/"decisions.csv",index=False)
    cols = "ds contrast delta low high users up down folds_up seeds_up f0 f1 f2 f3".split()+list(ce.SEEDS)
    stats = pd.DataFrame([r for ds,t in details.groupby("ds") for r in paired(ds,t)],columns=cols)
    stats.to_csv(OUT/"contrasts.csv",index=False)
    main = ["teacher-baseline","teacher-without_E","mix-baseline","forced-baseline","PG2-E2","PG2-CE","encoder","head"]
    print(stats[stats.contrast.isin(main)].iloc[:,:10].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
