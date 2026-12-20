"""Third stage. No separate evaluation trial pool. Hold out the whole subject."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"phase2"))
from teacher import crossfit
from inputs import teacher_features
from train import teachers
from windows import OUT

import numpy as np
import pandas as pd


def data():
    d = pd.read_csv(OUT/"index.csv").assign(eval=False)
    x = np.load(OUT/"windows.npy",allow_pickle=False)
    assert x.shape == (len(d),100,6) and np.isfinite(x).all()
    assert d.groupby("person").fold.nunique().eq(1).all()
    return d,x


def main(workers):
    d,x = data()
    path = OUT/"tree"
    path.mkdir(exist_ok=True)
    hints, q, ledger = teachers(d,teacher_features(x),person_cv=True)
    pd.DataFrame(ledger,columns="excluded scored_fold fit_windows scored_windows".split()).to_csv(
        path/"teachers.csv",index=False)
    np.savez_compressed(path/"teachers.npz",reference=q,**{
        "e_"+"_".join(map(str,s)):v for s,v in hints.items()})
    print("tree ready",len(hints),q.shape,flush=True)
    crossfit("REALDISP",workers,OUT/"deep",d,x,person_cv=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--workers",type=int,default=4)
    main(cli.parse_args().workers)
