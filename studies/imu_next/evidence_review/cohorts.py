"""Cross-check local private manifests against public row identities. Export counts only."""
from pathlib import Path
from itertools import combinations
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
M=P.parent/'partial_choice_20261212'
G=P.parent/'generalization_20261212'
CACHE=G.parents[4]/'data'/'ExtraSensory_intake'
R=P.parent/'reviewer_followup'
D=P.parent/'mean_recovery'
read=pd.read_csv

def inventory():
    def checked(f):
        return read(f).query("qc=='ok'").reset_index(drop=True)
    m=CACHE/M.name
    g=CACHE/G.name
    orig=checked(m/'manifest.csv')
    orig_pub=read(M/'records.csv')
    sources={part:(orig[orig.part==part],orig_pub[orig_pub.part==part]) for part in ['dev','locked']}
    sources.update(transfer=(checked(m/'transfer/qc.csv'),read(M/'transfer/tests.csv')),
        expanded=(checked(g/'archive/qc.csv'),read(G/'archive.csv')),
        fresh=(checked(g/'fresh/qc.csv'),read(G/'fresh.csv')),
        repeat=(checked(g/'followup/qc.csv'),read(G/'followup/test.csv')))
    out=[]
    for k,(a,b) in sources.items():
        for col in ['record','person','class_id','fold','label','platform']:
            np.testing.assert_array_equal(a[col],b[col])
        assert not a.duplicated(['uid','timestamp']).any()
        out.append([k,len(a),a.uid.nunique(),a.class_id.nunique(),a.groupby(['uid','bout']).ngroups])
    allrows=pd.concat([x for x,y in sources.values()])
    for key,val in [('uid','person'),('person','uid'),('uid','fold'),('class_id','label'),('label','class_id')]:
        assert allrows.groupby(key)[val].nunique().max()==1
    print('rows, unique uid-time, people',len(allrows),len(allrows.drop_duplicates(['uid','timestamp'])),allrows.uid.nunique())
    overlap=[]
    def pairs(a,k):return set(zip(a.uid,a[k]))
    for i,j in combinations(sources,2):
        a,b=sources[i][0],sources[j][0]
        same=pairs(a,'timestamp')&pairs(b,'timestamp')
        common=pairs(a,'bout')&pairs(b,'bout')
        overlap.append([i,j,len(set(a.uid)&set(b.uid)),len(same),len(common),sum(key in common for key in zip(b.uid,b.bout))])
    h=read(G/'p1/history_roles.csv')
    ext=sources['expanded'][0]
    assert set(h.record[h.add_to_diagnostic])==set(ext.record[~pd.MultiIndex.from_frame(ext[['uid','bout']]).isin(pairs(sources['dev'][0],'bout'))])
    assert not allrows[['timestamp','uid','bout','person','fold']].isna().any().any()
    frames=[pd.DataFrame(out,columns='cohort recordings people classes bouts'.split()),
            pd.DataFrame(overlap,columns='first second people_shared recording_shared bouts_shared second_rows_in_shared_bouts'.split())]
    for name,f in zip(['cohorts','overlaps'],frames):
        print(f.to_string(index=False))
        f.to_csv(P/(name+'.csv'),index=False)

if __name__=='__main__':inventory()
