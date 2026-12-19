"""Audit fixed held-out predictions against original rule hits and training support."""
from pathlib import Path
from zipfile import ZipFile
import sys

E=Path(__file__).resolve().parent
sys.path.insert(0,str(E.parent))
from intake import HERE,CACHE,ROOT,K,OLD,members,combinations,freeze_table,np,pd
from models import scores,FINAL
from bridge import waves

DEV=pd.read_csv(OLD/'records.csv').query("part=='dev'")
LABEL=DEV.groupby('class_id').label.first().sort_index()
BROAD=np.unique(LABEL.str.split(' + ',regex=False).str[0],return_inverse=True)[1]
EXT=pd.concat([DEV,pd.read_csv(HERE/'archive.csv')],ignore_index=True)
SUPPORT=DEV.groupby('class_id').person.nunique().sort_index().to_numpy()
assert (SUPPORT<=7).sum()==7 and (SUPPORT>=13).sum()==8
assert len(np.unique(BROAD))==6
BANDS={'2-7':SUPPORT<=7,'13-39':SUPPORT>=13}


def original_hits():
    path=E/'rule_hits.csv'
    parts=[]
    mapping=combinations(CACHE)
    indices=np.array([int(LABEL[LABEL==v].index[0]) for v in mapping.values()])
    assert np.array_equal(np.sort(indices),np.arange(K))
    for i,name in enumerate(['fresh','followup']):
        q=pd.read_csv(ROOT/name/'qc.csv').query("qc=='ok'")
        parts.append(q.assign(wave=i+1))
    d=pd.concat(parts,ignore_index=True)
    hit=np.zeros((len(d),K),int)
    with ZipFile(CACHE/'original_labels.zip') as f:
        names=members(f)
        for uid,g in d.groupby('uid'):
            x=pd.read_csv(f.open(names[uid]),compression='gzip').set_index('timestamp').loc[g.timestamp]
            x.columns=x.columns.str.removeprefix('original_label:')
            assert len(x)==len(g)
            for pos,keys in zip(indices,mapping.keys()):
                hit[g.index,pos]=(x[list(keys)].to_numpy()==1).all(1)
    np.testing.assert_array_equal(d.multi_rule,hit.sum(1)>1)
    assert hit.sum(1).min()==1
    chosen=indices[K-1-np.argmax(hit[:,indices[::-1]],axis=1)]
    np.testing.assert_array_equal(chosen,d.class_id)
    public=d[['wave','record','class_id','multi_rule']].copy()
    public['hits']=[' '.join(map(str,np.flatnonzero(v))) for v in hit]
    freeze_table(path,public)
    print('Original rules',len(d),'multiple',d.multi_rule.sum())


def analyze():
    hits=pd.read_csv(E/'rule_hits.csv')
    classes=[]; bands=[]; rows=[]; shifts=[]
    for wave,(d,methods) in enumerate(waves(),1):
        m=hits[hits.wave==wave].reset_index(drop=True)
        cols=['record','class_id','multi_rule']
        pd.testing.assert_frame_equal(m[cols],d[cols],check_dtype=False)
        hit=np.zeros((len(d),K),bool)
        for j,ids in enumerate(m.hits):
            hit[j,list(map(int,str(ids).split()))]=True
        y=d.class_id.to_numpy()
        assert hit[np.arange(len(y)),y].all()
        if wave==1: assert len(d)==500
        eligible={'all':np.ones(len(d),bool),'single_rule':m.multi_rule.eq(0).to_numpy(),
                  'multi_rule':m.multi_rule.eq(1).to_numpy(),'exclude_sleep':y!=1}
        for name in ('leaf1','shuffle','tuned','extra_leaf1','single','spread'):
            p=methods[name]
            assert p.shape==(len(FINAL),len(y),3)
            actual=p==y[None,:,None]
            broad=BROAD[p]==BROAD[y][None,:,None]
            any_hit=hit[np.arange(len(d))[None,:,None],p]
            assert not np.any(actual&~any_hit)
            train=EXT if name=='extra_leaf1' else DEV
            yfit=train.groupby('class_id').person.nunique()
            f1=[]
            for c in range(K):
                pos=y==c
                predicted=p==c
                tp=predicted[:,pos].sum((1,2))
                denom=predicted.sum((1,2))+3*pos.sum()
                value=200*tp/np.maximum(denom,1)
                f1.append(value)
                subset=d[pos]
                support=[train[(train.fold!=f)&(train.class_id==c)].person.nunique() for f in subset.fold.unique()]
                classes.append([wave,name,c,LABEL[c],SUPPORT[c],yfit.loc[c],min(support,default=np.nan),
                                max(support,default=np.nan),subset.person.nunique(),pos.sum(),subset.multi_rule.sum(),
                                tp.sum(),value.mean(),100*actual[:,pos].mean() if pos.any() else np.nan])
            f1=np.stack(f1)
            for label,mask in BANDS.items():
                pos=mask[y]
                bands.append([wave,name,label,mask.sum(),(f1[mask].max(1)>0).sum(),d[pos].person.nunique(),
                              pos.sum(),f1[mask].mean(),f1[mask].sum(0).mean()/K,100*actual[:,pos].mean(),
                              100*broad[:,pos].mean(),100*any_hit[:,pos].mean()])
            for group,take in eligible.items():
                value=scores(np.repeat(y[take],3),p[:,take].reshape(len(p),-1),K)
                if group=='all':
                    np.testing.assert_allclose(value[:,0],f1.mean(0))
                rows.append([wave,name,group,d[take].person.nunique(),take.sum(),len(np.unique(y[take])),
                             *value.mean(0),100*broad[:,take].mean(),100*any_hit[:,take].mean(),
                             100*(any_hit&~actual)[:,take].mean(),100*(broad&~actual)[:,take].mean()])
            for c in range(K):
                for q in range(K):
                    n=np.sum(p[:,y==c]==q)
                    if n:
                        alt=np.sum(((p==q)&any_hit)[:,y==c])
                        shifts.append([wave,name,c,q,n,alt,int(BROAD[c]==BROAD[q])])
    for fn,data,cols in [('classes',classes,'class_id label dev_people pool_people min_train_people max_train_people test_people records ambiguous correct_windows_all_seeds f1 accuracy'),
                         ('bands',bands,'dev_people classes nonzero_f1 test_people records mean_f1 contribution accuracy broad_accuracy any_hit'),
                         ('metrics',rows,'sample people records classes macro_f1 accuracy broad_accuracy any_hit other_rule broad_only'),
                         ('confusions',shifts,'actual predicted windows_all_seeds compatible same_broad')]:
        a=pd.DataFrame(data,columns=('wave model '+cols).split())
        a.to_csv(E/(fn+'.csv'),index=False,float_format='%.10g')
        if fn in ('metrics','bands'):
            print(a[a.model.isin(['leaf1','extra_leaf1','shuffle'])&(
                a['sample'].isin(['all','single_rule','exclude_sleep']) if fn=='metrics' else True)].round(2).to_string(index=False))


if __name__=='__main__':
    if '--sources' in sys.argv: original_hits()
    analyze()
