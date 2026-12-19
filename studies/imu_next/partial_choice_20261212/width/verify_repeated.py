"""Independent row-level audit for two training windows from the same recording."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from audit_pairs import RULES, candidate_sets

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WIDTHS = (84,168,257)
PARTS = ("dev","original","additional")


def load(cache):
    records = pd.read_csv(ROOT/"records.csv")
    targets = pd.read_csv(ROOT/"transfer"/"tests.csv")
    groups = []
    for part in ("dev","locked","transfer"):
        table = targets if part=="transfer" else records.loc[records.part==part]
        with np.load(cache/ROOT.name/"width"/f"{part}.npz") as a:
            np.testing.assert_array_equal(a["lengths"],WIDTHS)
            np.testing.assert_array_equal(a["record"],table.record)
            x = a["audio"]
        assert x.dtype == np.float32 and np.isfinite(x).all()
        if part=="transfer":
            x = x[:,targets.status.ne("new_person").to_numpy()]
        groups.append(x)
    assert [x.shape[1] for x in groups] == [582,512,412]
    # Use global row ordinals rather than the overlapping per-batch record identifiers.
    return np.concatenate(groups,axis=1)


def audit(x,width,slot):
    if slot==-1:
        # Reverse uniqueness uses the complete outer query batch, including all positions.
        train = x[:582].reshape(-1,52)
        query = x[582:].reshape(-1,52)
        reference = np.repeat(np.arange(582),3)
        targets = np.repeat(np.arange(582,1506),3)
        groups = PARTS[1:]
    else:
        train = np.delete(x[:582],slot,axis=1).reshape(-1,52)
        query = x[:,slot]
        reference = np.repeat(np.arange(582),2)
        targets = np.arange(1506)
        groups = PARTS
    assert len(train)==len(reference) and len(query)==len(targets)
    tallies = {(part,rule):Counter() for part in groups for rule in RULES}
    for index,candidates in enumerate(candidate_sets(train,query)):
        target = targets[index]
        part = PARTS[0 if target<582 else 1 if target<1094 else 2]
        shared = part=="dev" and width>84
        for rule,hits in zip(RULES,candidates):
            origins = {reference[i] for i in hits}
            same_record = target in origins
            foreign = bool(origins-{target})
            correct = shared and same_record
            tally = tallies[part,rule]
            tally.update(queries=1, alarms=int(bool(hits)), same_record=int(same_record),
                         correct=int(correct), wrong_record=int(foreign),
                         same_and_wrong=int(same_record and foreign),
                         correct_and_wrong=int(correct and foreign),
                         correct_only=int(correct and not foreign),
                         unique_row=int(len(hits)==1), unique_origin=int(len(origins)==1),
                         true_overlap=int(shared), missed=int(shared and not correct),
                         false_alarm=int(not shared and bool(hits)))
    for (part,rule),counts in tallies.items():
        assert counts["alarms"] == counts["same_record"]+counts["wrong_record"]-counts["same_and_wrong"]
        assert counts["true_overlap"] == counts["correct"]+counts["missed"]
        yield dict(width=width,slot=slot,subset=part,rule=rule,train_rows=len(train),
                   query_batch=len(query),**counts)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("cache",type=Path)
    data = load(parser.parse_args().cache)
    results = [row for x,w in zip(data,WIDTHS) for slot in (0,1,2,-1) for row in audit(x,w,slot)]
    table = pd.DataFrame(results)
    assert len(table)==165
    table.to_csv(HERE/"verification_repeated.csv",index=False)
    print(table.groupby(["width",table.slot.eq(-1).rename("outer_only"),"rule"])[["queries","alarms","correct","wrong_record",
          "correct_and_wrong","false_alarm"]].sum().to_string())
