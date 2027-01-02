"""Public verification: only two included aggregate CSVs and two published result tables."""
from pathlib import Path
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
GROUPS={'MOT':['MOT'],'WISDM':['WISDM'],'AICOS':['AICOS'],'MW':['MOT','WISDM']}

def main():
    a=pd.read_csv(D/'fold_seed_method.csv.gz')
    trans=pd.read_csv(D/'paired_decision_counts.csv.gz')
    k=['dataset','fold','seed','method']
    assert len(a)==896 and not a.duplicated(k).any()
    assert not trans.duplicated(['dataset','fold','seed','contrast','true_class','reference_prediction',
                                'candidate_prediction']).any()
    n=trans.groupby(['dataset','fold','seed','contrast']).n_windows.sum()
    assert n.groupby(level=[0,1,2]).nunique().eq(1).all()
    assert n.groupby(level=[0,1,2]).size().eq(12).all()
    assert a.groupby(['dataset','fold','seed']).method.nunique().eq(16).all()
    assert (a.groupby(['dataset','seed','method']).n_people.sum()
            ==a.groupby(['dataset','seed','method']).n_people.sum().index.get_level_values(0)
            .map({'MOT':24,'WISDM':48,'AICOS':22})).all()
    cols=['F1','NLL','within','walk_error','reverse_error','walk_recall','stairs_recall','fix','harm']
    means=pd.read_csv(D.parent/'means.csv').set_index(['group','method'])
    w=a.set_index(['dataset','seed','method','fold'])
    # A missing within value for a nonprobed baseline must not become zero.
    byseed=w[cols].mul(w.n_people,axis=0).groupby(level=[0,1,2]).sum(min_count=1).div(
        w.n_people.groupby(level=[0,1,2]).sum(),axis=0)
    byds=byseed.groupby(level=[0,2]).mean()
    err=0.
    for name,ds in GROUPS.items():
        m=byds.loc[ds].groupby(level=1).mean()
        ref=means.loc[name,cols].loc[m.index]
        np.testing.assert_allclose(m,ref,rtol=0,atol=7e-8,equal_nan=True)
        err=max(err,float(np.nanmax(np.abs(m-ref))))
    agg=trans.assign(ref_ok=trans.true_class==trans.reference_prediction,
                     cand_ok=trans.true_class==trans.candidate_prediction)
    agg['corrected']=agg.n_windows*(agg.cand_ok & ~agg.ref_ok)
    agg['broken']=agg.n_windows*(~agg.cand_ok & agg.ref_ok)
    # These are pooled window counts across seeds. Repeated windows are NOT new participants.
    pool=agg[(agg.dataset=='MOT')&(agg.seed==9101)&(agg.contrast=='DJ-P6J')]
    print('56 fold/seed combinations; 16 methods; 12 paired comparisons.')
    print('Max absolute difference to published means:',err)
    print('Example: MotionSense seed 9101, DJ vs P6J, pooled over held folds.')
    print(pool[['n_windows','corrected','broken']].sum().to_string())
    print('MW HDJ-HDPerm mean F1 / within-Q2 differences:')
    main=byds.loc[['MOT','WISDM']].groupby(level=1).mean()
    print((main.loc['HDJ']-main.loc['HDPerm'])[['F1','within']].to_string())


if __name__=='__main__':
    main()
