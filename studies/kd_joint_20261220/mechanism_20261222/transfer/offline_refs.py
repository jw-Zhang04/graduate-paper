"""Offline test references from the same exclusion pairs that supplied training targets."""
from pathlib import Path
import sys

DIR = Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent))
from allocation import ROOT, OUT, PANELS, FOLDS, SEEDS, np, pd, ce, torch, inputs, tables
from fit_allocation import setup
from regroup.refit import DEST, forests
from teachers import scorer
from wisdm_reference import align


def predict(panel):
    ds = PANELS[panel]
    d,_,raw,test,acc,ref = inputs(ds)
    if ds=="WISDM":
        six,ok,_ = align(test,acc)
        with np.load(ROOT/"selection/results/WISDM/ref_acc.npz") as archive:
            np.testing.assert_array_equal(ok,archive["valid"])
    else:
        ok = np.ones(len(test),bool)
        assert ref.min()>=0
        six = raw[ref]
        np.testing.assert_array_equal(six[:,:,:3],acc)
    extra = (d.view!="other") if ds=="MOT" else None
    if extra is not None:
        assert set(d[extra].trial).isdisjoint(test.trial)
        assert len(d[extra])==3243 and d[extra].groupby("person").y.nunique().eq(6).all()
    arrays = {"valid":ok}
    for h in FOLDS:
        train = d[d.fold!=h].reset_index(drop=True)
        assert set(train.person).isdisjoint(test[test.fold==h].person)
        original = scorer(panel,h,d,raw)
        variants = [("original",train)]
        if panel!="deep":
            plan = pd.read_csv(DEST/panel/"groups.csv")
            groups = plan[plan.h==h].set_index("person").v
            new = train.assign(fold=train.person.map(groups))
            clf,ledger = forests(new,raw[d.fold!=h],test[test.fold==h])
            saved = pd.read_csv(DEST/panel/"teachers.csv",dtype={"teacher":str,"outer":str,"score":str})
            pd.testing.assert_frame_equal(pd.DataFrame(ledger),saved[saved.h==h].reset_index(drop=True))
            variants.append(("regrouped",new))
        for version,t in variants:
            for v in FOLDS:
                if h==v:
                    continue
                def estimate(s):
                    if version=="original":
                        return original(v,s)
                    p = clf[v].predict_proba(ce.train.teacher_features(s))
                    return ce.train.soften(p.astype("float32")).astype("float32")
                tag = f"{version}_{h}_{v}"
                arrays[tag] = estimate(six[(test.fold.to_numpy()==h)&ok])
                if extra is not None:
                    arrays[tag+"_trial"] = estimate(raw[(d.fold==h)&extra])
        print(panel,h,"replayed",original.error,flush=True)
    np.savez(DIR/(panel+".npz"),**arrays)


if __name__=="__main__":
    setup()
    for panel in sys.argv[1:] or PANELS:
        predict(panel)
