"""Transfer the two-channel match rule to UCI HAR gyroscope windows with known index overlap."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from design import save
from extrema import matches
from uci_control.panels import reconstruct


def stats(series):
    return np.concatenate([f(series,axis=1) for f in (np.mean,np.std,np.min,np.max)],axis=1).astype(np.float32)


def compare(archive, name):
    panel, data = reconstruct(archive,name)
    raw = data["body_gyro"]
    rows = []
    for side,p in np.ndindex(2,2):
        left = 1 if side==0 else 5
        near = 2 if side==0 else 4
        ix = 64*left+np.arange(p,128,2)
        gal = stats(raw[:,ix])
        for opposite in (0,1):
            for label,t in (("near",near),("far",6-near),("same_time",left)):
                jx = 64*t+np.arange(p^opposite,128,2)
                h = np.intersect1d(ix,jx).size
                assert h==(0 if opposite else {"near":32,"far":0,"same_time":64}[label])
                query = stats(raw[:,jx])
                if h==64:
                    np.testing.assert_array_equal(query,gal)
                for rare in (False,True):
                    matrix=matches(query,gal,rare=rare,channels=3)
                    source = matrix.diagonal().copy() if h else np.zeros(len(panel))
                    top = matrix.max(axis=1)
                    tied = (matrix==top[:,None]).sum(axis=1)>1
                    if h:
                        np.fill_diagonal(matrix,-1)
                    wrong = matrix.max(axis=1)
                    if h==64 and not rare:
                        assert (source==3).all()
                    for limit in (1,2,3):
                        rows.append(dict(group=name,people=panel.subject.nunique(),bank=len(panel),
                                         training_window=left,parity=p,opposite=opposite,query=label,h=h,
                                         rule="unique" if rare else "raw",threshold=limit,queries=len(panel),
                                         alerts=(top>=limit).sum(),tie=((top>=limit)&tied).sum(),
                                         correct=((top>=limit)&(source>wrong)).sum(),
                                         wrong=((top>=limit)&(source<wrong)&~tied).sum(),
                                         wrong_candidate=(wrong>=limit).sum()))
    return rows


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("cache",type=Path)
    path=parser.parse_args().cache.parent/"UCI-HAR.zip"
    with threadpool_limits(limits=1):
        result=pd.DataFrame(compare(path,"train")+compare(path,"test"))
    assert (result.alerts==result.correct+result.wrong+result.tie).all()
    save(result,"diagnostics/extrema_uci_detail.csv")
    group=["group","people","bank","opposite","query","h","rule","threshold"]
    fields=["queries","alerts","tie","correct","wrong","wrong_candidate"]
    table=result.groupby(group,as_index=False)[fields].sum()
    table["rate"]=100*table.alerts/table.queries
    table["unique_recovery"]=np.where(table.h>0,100*table.correct/table.queries,np.nan)
    save(table,"diagnostics/extrema_uci.csv")
