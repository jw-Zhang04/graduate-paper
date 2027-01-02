"""Export a shareable, aggregate experiment dataset. No personal IDs or window rows."""
from pathlib import Path
import gzip
import numpy as np
import pandas as pd
from independent_audit import HERE, SOURCE, TIME, RUNS, CONTRASTS, BASE_SEEDS

NAMES={'MOT':('down','up','walk','run','stand','sit'),
       'WISDM':('walk','run','stairs','sit','stand'),
       'AICOS':('walk','run','up','down','sit','stand')}
METRICS=('F1','NLL','within','walk_error','reverse_error','walk_recall','stairs_recall','fix','harm')
OUT=HERE/'public_data'


def write_gzip(df, filename):
    data=df.to_csv(index=False,lineterminator='\n',float_format='%.10g').encode('utf8')
    (OUT/filename).write_bytes(gzip.compress(data,compresslevel=9,mtime=0))


def export():
    OUT.mkdir(exist_ok=True)
    summary=[]; change=[]
    for f in sorted(SOURCE.glob('*.npz')):
        ds,h,s=f.stem.split('_');h,s=int(h),int(s)
        label=NAMES[ds]; k=len(label)
        a=pd.read_csv(SOURCE/(f.stem+'_people.csv'))
        assert set(a.ds)=={ds} and set(a.fold)=={h} and set(a.seed)=={s}
        n=a.person.nunique()
        assert n>=4 and a.groupby('method').person.nunique().eq(n).all()
        for method,g in a.groupby('method'):
            summary.append((ds,h,s,method,n,*g[list(METRICS)].mean()))
        ctrl=f.stem if s in BASE_SEEDS else f.stem+'_controls'
        with np.load(f) as z, np.load(TIME/(ctrl+'.npz')) as c:
            scores={name:z[name].argmax(1) for name in z if name not in ('y','person','hard')}
            scores['P6Perm']=c['P6Perm'].argmax(1); y=z['y']
        for contrast in CONTRASTS:
            candidate,ref=contrast.split('-')
            counts=np.bincount((y*k+scores[ref])*k+scores[candidate],minlength=k**3).reshape(k,k,k)
            for truth,old,new in zip(*np.nonzero(counts)):
                change.append((ds,h,s,contrast,label[truth],label[old],label[new],counts[truth,old,new]))
    write_gzip(pd.DataFrame(summary,columns=['dataset','fold','seed','method','n_people',*METRICS]),
               'fold_seed_method.csv.gz')
    write_gzip(pd.DataFrame(change,columns=['dataset','fold','seed','contrast','true_class',
                                            'reference_prediction','candidate_prediction','n_windows']),
               'paired_decision_counts.csv.gz')
    print('Exported fold-seed-method rows:',len(summary),'nonempty paired cells:',len(change))


if __name__=='__main__':
    export()
