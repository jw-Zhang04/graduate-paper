"""Trace matching summary coordinates to common raw MFCC frame indices, without assuming no ties."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from design import HERE, PRIVATE, LEVELS, meta, save


def scan(raw, slots):
    # h=0 uses the separated natural endpoints. Last entry checks the just-touching blocks.
    starts = np.array([[0,173]]+[[3+h,171-h] for h in range(1,85)]+[[3,171]])
    h = np.r_[np.arange(85),0]
    blocks = np.lib.stride_tricks.sliding_window_view(raw[:257],84,axis=0)
    assert blocks.shape == (174,13,84)
    low,high = blocks.min(-1),blocks.max(-1)
    stack = np.concatenate([low[starts],high[starts]],axis=-1)
    np.testing.assert_array_equal(stack[list(LEVELS)].astype(np.float32),slots[...,26:])
    def proof(table):
        v = table[87]
        shared = raw[87:171]==v
        assert shared.any(axis=0).all()
        seen = []
        for edge,active in enumerate((shared,shared[::-1])):
            mask = np.vstack([np.zeros(13,bool),np.logical_or.accumulate(active,axis=0)])[h]
            same = table[starts[:,edge]]==v
            seen.append(mask & same)
        return np.stack(seen,axis=1)
    def equal(table):
        return table[starts].astype(np.float32)==table[87].astype(np.float32)
    mi,ma = proof(low),proof(high)
    flo = equal(low)|equal(high)
    assert not (mi|ma)[[0,-1]].any() and (mi&ma)[84].all()
    assert np.all(~(mi|ma)|flo)
    return flo,mi|ma,mi&ma


def run(cache):
    dev=meta("dev")
    folder = cache/PRIVATE
    candidates=pd.read_csv(folder/"candidates.csv")
    with np.load(folder/"dev.npz") as z:
        np.testing.assert_array_equal(dev.record,z["record"])
        shifts=z["shifts"]
    calls=[]
    for i, rec in enumerate(dev.record):
        row=candidates.iloc[rec]
        path=folder/"raw"/f"{int(row.person):02}_{int(row.timestamp)}_audio.dat"
        values = np.loadtxt(path,delimiter=",",usecols=range(13))
        calls.append(scan(values,shifts[i]))
    flags,actual,double = (np.stack(part).transpose(1,0,2,3).reshape(86,-1,13) for part in zip(*calls))
    rows,channels=[],[]
    for j in range(86):
        h = j if j<85 else 0
        size = 2*84-h
        expected = 2*h/size - h*(h-1)/(size*(size-1))
        votes, physical = flags[j].sum(axis=-1), actual[j].sum(axis=-1)
        tag = dict(h=h,adjacent=int(j==85))
        rows.append(dict(**tag,queries=len(votes),channels=13,
                         min_or_max_p_ideal=expected,min_or_max_p_empirical=actual[j].mean(),
                         both_p_empirical=double[j].mean(),matched_float=flags[j].sum(),
                         shared_frame=actual[j].sum(),extra_matches=(flags[j]&~actual[j]).sum(),
                         float_at_least_two=(votes>=2).sum(),verified_two=(physical>=2).sum(),
                         only_by_coincidence=((votes>=2)&(physical<2)).sum(),
                         physical_rate=100*(physical>=2).mean()))
        for c in range(13):
            channels.append(dict(**tag,coefficient=c,queries=len(votes),
                                 shared=actual[j,:,c].sum(),matched=flags[j,:,c].sum()))
    frame=pd.DataFrame(rows)
    main=pd.read_csv(HERE/"diagnostics"/"extrema_summary.csv")
    result=main[(main.scope=="all") & (main.precision=="float32") & (main.side=="A") & (main.threshold==2)]
    for value in LEVELS[1:]:
        # Every held-out window from a given development recording appears twice in the six roles.
        expected=result.loc[result.h==value,"source_above"].item()
        assert frame.iloc[value].float_at_least_two*2==expected
    save(frame,"diagnostics/extrema_curve.csv")
    save(pd.DataFrame(channels),"diagnostics/extrema_channels.csv")
    print("Traced raw extrema in",len(dev),"recordings, with two directions and 86 positions per edge.")


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("cache",type=Path)
    run(ap.parse_args().cache)
