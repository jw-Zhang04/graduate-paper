"""Freeze recording roles before any input arrays are read. Only development ids for phones."""
from pathlib import Path
import numpy as np
import pandas as pd

F = Path(__file__).resolve().parent
PHONE = F.parents[2]/'partial_choice_20261212'
FIHI = F.parents[1]/'fihi'
DATA = F.parents[6]/'data'


def datasets():
    idx = pd.read_csv(PHONE/'records.csv', usecols=['part']).part.eq('dev')
    ids = pd.read_csv(PHONE/'records.csv', skiprows=np.flatnonzero(~idx)+1,
                      usecols=['record','person','class_id','fold'])
    roles = pd.read_csv(PHONE/'roles.csv')
    assert len(ids)==582 and ids.person.nunique()==50
    assert ids.groupby('person').fold.nunique().eq(1).all()
    assert set(roles.B)==set(ids.record)
    assert roles.groupby(['direction','round']).size().tolist()==[194]*6
    yield 'phone', ids, roles
    d = pd.read_csv(FIHI/'records.csv')
    assert len(d)==600 and d.person.nunique()==15 and d.eligible.eq(1).all()
    assert d.trial.isin([1,2]).all() and not d.duplicated(['person','class_id','trial']).any()
    blocks = []
    for t in (1,2):
        a,b = [d.loc[d.trial==k] for k in [t,3-t]]
        blocks.append(pd.DataFrame(dict(direction=0,round=t-1,A=a.record.values,B=b.record.values)))
    yield 'fihi', d[['record','person','class_id']], pd.concat(blocks,ignore_index=True)


def verify(d, roles):
    assert d.record.is_unique
    lookup = d.set_index('record')
    for _, g in roles.groupby('direction'):
        np.testing.assert_array_equal(np.sort(g.B), np.sort(d.record))
        for _, frame in g.groupby('round'):
            cols = [c for c in ['A','B','C'] if c in roles]
            np.testing.assert_array_equal(np.sort(frame[cols].to_numpy().ravel()),np.sort(d.record))
            for col in cols:
                np.testing.assert_array_equal(lookup.loc[frame[col],['person','class_id']].values,
                                              lookup.loc[frame.B,['person','class_id']].values)


def manifest(write=False):
    for dataset,d,roles in datasets():
        verify(d, roles)
        file = F/(dataset+'_roles.csv')
        table = roles.merge(d, left_on='B',right_on='record',validate='m:1',sort=False).drop(columns='record')
        if write and not file.exists():
            table.to_csv(file,index=False)
        pd.testing.assert_frame_equal(pd.read_csv(file),table)
        yield dataset,d,roles


if __name__=='__main__':
    for name,d,r in manifest(True):
        print(name,len(d),len(r),DATA)
