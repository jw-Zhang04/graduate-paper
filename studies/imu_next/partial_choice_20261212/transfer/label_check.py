"""Score frozen predictions against all satisfied mapping rules as a sensitivity check."""
import argparse
import ast
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
SEEDS = np.arange(2101, 2141)
METHODS = ("common_g", "native")
SUBSETS = ("seen", "new_pair")


def write(name, rows):
    pd.DataFrame(rows).to_csv(HERE/f"label_check_{name}.csv", index=False, float_format="%.12g")


def reconstruct(cache):
    private = cache/HERE.parent.name
    main = pd.read_csv(private/"manifest.csv")
    test = pd.read_csv(private/"transfer"/"qc.csv").query("qc=='ok'").reset_index(drop=True)
    for source, file in ((main, HERE.parent/"records.csv"), (test, HERE/"tests.csv")):
        public = pd.read_csv(file)
        pd.testing.assert_frame_equal(source[public.columns], public, check_dtype=False)
    test["part"] = "transfer"
    all_rows = pd.concat([main, test], ignore_index=True)
    assert all_rows.part.value_counts().to_dict() == {"dev":582, "locked":512, "transfer":419}
    assert not all_rows.duplicated(["uid","timestamp"]).any()
    assert not all_rows.duplicated(["part","record"]).any()
    notebook = json.loads((cache/"02-label_mapping_multiclass_extrasensory.ipynb").read_text(encoding="utf8"))
    code = ast.parse("".join(notebook["cells"][0]["source"]))
    rules, = [ast.literal_eval(node.value) for node in code.body if isinstance(node, ast.Assign)
              and any(isinstance(k,ast.Name) and k.id=="combinations" for k in node.targets)]
    ids = dict(zip(main.label, main.class_id))
    assert len(rules)==len(ids)==15 and set(rules.values())==set(ids)
    assert set(ids.values())==set(range(15))
    np.testing.assert_array_equal(all_rows.label.map(ids), all_rows.class_id)
    columns = ["timestamp"]+["original_label:"+v for v in sorted({key for keys in rules for key in keys})]
    valid = np.zeros((len(all_rows), len(ids)), bool)
    chosen = np.full(len(valid), -1)
    ordered = [ids[name] for name in rules.values()]
    with ZipFile(cache/"original_labels.zip") as archive:
        by_user = {s.rsplit("/",1)[-1].split(".")[0]:s for s in archive.namelist() if s.endswith("csv.gz")}
        for uid, data in all_rows.groupby("uid",sort=False):
            with archive.open(by_user[uid]) as f:
                labels = pd.read_csv(f, compression="gzip", usecols=columns).set_index("timestamp", verify_integrity=True)
            labels = labels.loc[data.timestamp].eq(1)
            labels.columns = labels.columns.str.removeprefix("original_label:")
            idx = data.index.to_numpy()
            for terms,name in rules.items():
                yes = labels[list(terms)].all(axis=1).to_numpy()
                valid[idx,ids[name]] = yes
                chosen[idx[yes]] = ids[name]
    num = valid.sum(axis=1)
    np.testing.assert_array_equal(chosen, all_rows.class_id)
    np.testing.assert_array_equal(num>1, all_rows.multi_rule.astype(bool))
    assert (num>=1).all()
    out = all_rows[["part","record","class_id"]].copy()
    out["rule_count"] = num
    out["matched_in_mapping_order"] = ["|".join(str(j) for j in ordered if mask[j]) for mask in valid]
    write("rules",out)
    dev = main[main.part=="dev"]
    known = np.zeros((len(test),15),bool)
    for i,row in test.iterrows():
        known[i,dev.loc[dev.person==row.person,"class_id"].to_numpy()] = True
    actual = known[np.arange(len(test)),test.class_id]
    np.testing.assert_array_equal(test.status,np.where(actual,"seen",np.where(known.any(axis=1),"new_pair","new_person")))
    test_rules = valid[len(main):]
    overlaps = (test_rules & known).any(axis=1)
    who = test.groupby("person").status.nunique()
    both = test.person.isin(who[who==2].index)
    assert both.sum()==282 and test.loc[both,"person"].nunique()==31
    support = []
    def count(group, data, n, extra=None):
        row = dict(group=group,people=data.person.nunique(),records=len(data),multi=int((n>1).sum()),
                   multi_people=data.loc[n>1,"person"].nunique(),max_rules=n.max(),
                   new_with_old_alternative=extra)
        row.update({f"count_{k}":int((n==k).sum()) for k in range(1,num.max()+1)})
        support.append(row)
    for part, data in all_rows.groupby("part", sort=False):
        count(part,data,num[data.index])
    for group, mask in (("eligible",test.status!="new_person"),("seen",test.status=="seen"),
                        ("new_pair",test.status=="new_pair"),("both",both),
                        ("both_seen",both & (test.status=="seen")),("both_new_pair",both & (test.status=="new_pair"))):
        count(group,test[mask],test_rules[mask].sum(axis=1),int((mask & (test.status=="new_pair") & overlaps).sum()))
    write("support",support)
    print(pd.DataFrame(support).to_string(index=False),flush=True)
    return test,test_rules,both.to_numpy()


def score(t, valid, p, results, regime, subset, method, history):
    # p axes: seed, recording, window. A recorded prediction is counted at most once.
    assert p.shape==(40,len(t),3) and p.min()>=0 and p.max()<15
    strict = p==t.class_id.to_numpy()[:,None]
    any_hit = valid[np.arange(len(t))[:,None],p]
    assert not (strict & ~any_hit).any()
    improved = any_hit & ~strict
    assert not improved[:,t.multi_rule.to_numpy()==0].any()
    persons = t.person.to_numpy()
    rates = np.stack([strict,any_hit],axis=-1).mean(axis=(0,2))*100
    mean = pd.DataFrame(rates).groupby(persons).mean()
    a,b = mean.mean(axis=0)
    key = dict(regime=regime,subset=subset,method=method,history=history)
    results["scores"].append(dict(**key,people=len(mean),records=len(t),prediction_count=p.size,
                                   recovered=int(improved.sum()),affected_records=int(improved.any(axis=(0,2)).sum()),
                                   affected_people=int((mean[1]>mean[0]).sum()),strict=a,any_rule=b,change=b-a))
    for record,count,ambiguous in zip(t.record,improved.sum(axis=(0,2)),t.multi_rule):
        if ambiguous:
            results["recovered"].append(dict(**key,record=record,recovered=count))
    return mean


def summarize(changes, regime, subset, comparison, mat):
    # paired difference per participant under original and alternative evaluation
    a,b = mat.mean(axis=0)
    diff = mat[1]-mat[0]
    changes.append(dict(regime=regime,subset=subset,comparison=comparison,people=len(mat),
                        strict=a,any_rule=b,change=b-a,changed_people=int((diff.abs()>1e-8).sum()),
                        individuals_min=diff.min(),individuals_max=diff.max()))


def standard(t,valid,results,changes):
    reference = pd.read_csv(HERE/"person_accuracy.csv").query("subset=='all'").set_index(["regime","person"])
    keep = t.status.to_numpy()!="new_person"
    assert keep.sum()==412
    with np.load(HERE/"regular.npz") as a:
        np.testing.assert_array_equal(a["record"],t.record)
        np.testing.assert_array_equal(a["seeds"],SEEDS)
        np.testing.assert_array_equal(a["branches"][:3],[*METHODS,"shuffle"])
        pred = a["pred"]
    for r,regime in enumerate(("full","held_person")):
        values = {}
        for j,method in enumerate((*METHODS,"shuffle")):
            m = score(t[keep],valid[keep],pred[r,:,j][:,keep],results,regime,"all",method,"standard")
            np.testing.assert_allclose(m[0],reference.loc[regime,method].reindex(m.index),rtol=0,atol=1e-7)
            values[method] = m
        for other in ("native","shuffle"):
            summarize(changes,regime,"all","common_g_minus_"+other,values["common_g"]-values[other])


def histories(t,valid,both,results,changes):
    ref = pd.read_csv(HERE/"matched_people.csv").set_index(["method","subset","person"]).sort_index()
    archive = np.full((40,2,2,len(t),3),-1,np.int8)
    for person,idx in t[both].groupby("person").groups.items():
        with np.load(HERE/"history"/f"person_{person:02}.npz") as a:
            np.testing.assert_array_equal(a["record"],t.loc[idx,"record"])
            np.testing.assert_array_equal(a["seeds"],SEEDS)
            np.testing.assert_array_equal(a["branches"],METHODS)
            archive[:,:,:,idx,:] = a["pred"]
    for j,method in enumerate(METHODS):
        deltas = []
        for subset in SUBSETS:
            use = both & (t.status.to_numpy()==subset)
            acc = []
            for h,history in enumerate(("without","with")):
                m = score(t[use],valid[use],archive[:,j,h][:,use],results,"paired",subset,method,history)
                check = ref["accuracy_"+history].xs((method,subset)).reindex(m.index)
                np.testing.assert_allclose(m[0],check,rtol=0,atol=1e-7)
                acc.append(m)
            deltas.append(acc[1]-acc[0])
        deltas.append(deltas[0]-deltas[1])
        for subset,value in zip((*SUBSETS,"seen_minus_new"),deltas):
            assert len(value)==31 and not value.isna().any().any()
            summarize(changes,"paired",subset,method+"_with_minus_without",value)
        if j==0:
            # Reuse the original participant draws and maximum absolute shift for these three effects.
            pop = np.stack([x.to_numpy() for x in deltas],axis=-1)
            weights = np.random.default_rng(121207).multinomial(31,np.full(31,1/31),size=2000)/31
            bands = []
            for ix,name in enumerate(("strict","any_rule","change")):
                x = pop[:,ix] if ix!=2 else pop[:,1]-pop[:,0]
                q = x.mean(axis=0)
                width = np.quantile(np.abs(weights@x-q).max(axis=1),.95)
                for label,p in zip((*SUBSETS,"seen_minus_new"),q):
                    bands.append(dict(rule=name,contrast=label,point=p,simultaneous_low=p-width,
                                      simultaneous_high=p+width))
            z = pd.DataFrame(bands)
            old = pd.read_csv(HERE/"matched_effects.csv").query(
                "sample=='both' and metric=='accuracy' and method=='common_g'").set_index("contrast")
            orig = z.query("rule=='strict'").set_index("contrast")
            fields = ["point","simultaneous_low","simultaneous_high"]
            np.testing.assert_allclose(orig[fields],old.loc[orig.index,fields],atol=1e-7,rtol=0)
            write("bands",z)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache",type=Path)
    with threadpool_limits(limits=1):
        t,valid,both = reconstruct(parser.parse_args().cache)
        results,changes = {"scores":[],"recovered":[]},[]
        standard(t,valid,results,changes)
        histories(t,valid,both,results,changes)
        for key,rows in results.items():
            write(key,rows)
        write("effects",changes)
    print(pd.DataFrame(changes).round(4).to_string(index=False))
