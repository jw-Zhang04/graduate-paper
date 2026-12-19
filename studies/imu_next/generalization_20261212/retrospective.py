"""Re-read old outer predictions only. No re-selection or extra training on these tests."""
from intake import HERE, OLD, PREV, K
import numpy as np
import pandas as pd
from design import meta, FINAL, macro

dev, test = meta('dev'), meta('locked')
source = pd.read_csv(PREV/'manifest.csv')
d=source[source.part=='dev']
s=source[source.part=='locked'].copy().reset_index(drop=True)
pd.testing.assert_frame_equal(test,s[test.columns],check_dtype=False)
strict=(s.timestamp>=s.person.map(d.groupby('person').timestamp.max())+3600)
same=pd.MultiIndex.from_frame(s[['person','bout']]).isin(pd.MultiIndex.from_frame(d[['person','bout']]))
strict = strict & ~same
np.testing.assert_array_equal(~same,test.different_bout)
np.testing.assert_array_equal(strict,test[['hour_apart','later_all','different_bout']].all(axis=1))
assert same.sum()==113 and strict.sum()==191 and len(s)==512
parts={'full':np.ones(len(s),bool),'same_bout':same,'other_bout_not_forward':~(same|strict),'forward':strict}
scores=[]; details=[]; pairs=[]; support=[]
for mode in ('known','unseen'):
    pred=np.full((2,2,len(FINAL),len(s),3),-1,np.int8)
    for f in ([-1] if mode=='known' else range(5)):
        train=dev[dev.fold!=f]
        mask=(test.fold==f).to_numpy() if f>=0 else np.ones(len(s),bool)
        if f>=0: assert set(train.person).isdisjoint(test[mask].person)
        with np.load(OLD/'predictions'/f'outer_{f}.npz') as v:
            np.testing.assert_array_equal(v['seeds'],FINAL)
            np.testing.assert_array_equal(v['idx'],np.flatnonzero(mask))
            pred[:,:,:,mask]=v['pred'][[0,2],:2]
        for c in range(K):
            a=train[train.class_id==c]
            b=test[mask & test.class_id.eq(c)]
            support.append([mode,f,c,dev[dev.class_id==c].label.iat[0],a.person.nunique(),len(a),b.person.nunique(),len(b)])
    assert pred.min()>=0
    for j,leaf in enumerate([1,5]):
        for k,units in enumerate(['native','common_g']):
            p=pred[j,k]
            correct=(p==s.class_id.to_numpy()[None,:,None]).mean(axis=(0,2))*100
            for name,mask in parts.items():
                view=test[mask]
                y=np.repeat(view.class_id.to_numpy(),3)
                check=p[:,np.asarray(mask),:].reshape(len(FINAL),-1)
                f1=macro(y,check).mean()
                acc=(check==y).mean()*100
                scores.append([mode,leaf,units,name,view.person.nunique(),len(view),view.class_id.nunique(),
                               f1,acc,correct[mask].mean()])
                assert np.isclose(acc,correct[mask].mean())
                for c,rows in view.groupby('label'):
                    details.append([mode,leaf,units,name,c,len(rows),rows.person.nunique(),correct[rows.index].mean()])
            g=pd.DataFrame({'person':s.person,'class_id':s.class_id,'acc':correct,
                            'part':np.select([same,strict],['same','forward'],'other')})
            joined=g.groupby(['person','class_id','part']).acc.mean().unstack()
            for left,right in [('same','forward'),('same','other'),('other','forward')]:
                a=joined[[left,right]].dropna()
                delta=(a[left]-a[right]).groupby(level='person').mean()
                pairs.append([mode,leaf,units,left,right,len(a),len(delta),a[left].mean(),a[right].mean(),
                              delta.mean(),(delta>0).sum(),(delta<0).sum()])
for name,values,columns in [
    ('old_scores',scores,'mode leaf unit subset people records classes macro_f1 accuracy check_accuracy'),
    ('old_support',support,'mode fold class_id label train_people train_n test_people test_n'),
    ('old_classes',details,'mode leaf unit subset label records people accuracy'),
    ('old_matched',pairs,'mode leaf unit left right pairs people left_group_mean right_group_mean person_difference positive negative')]:
    result=pd.DataFrame(values,columns=columns.split())
    if name=='old_scores': result=result.drop(columns='check_accuracy')
    result.to_csv(HERE/(name+'.csv'),index=False,float_format='%.10g')
    if name in ('old_scores','old_matched'):
        print(result[(result.leaf==1)&(result.unit=='common_g')].round(3).to_string(index=False))
    elif name=='old_support': print(result.query('train_n == 0').to_string(index=False))
