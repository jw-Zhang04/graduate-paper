"""Only at scoring time join trial 4/5 predictions to their activity labels."""
from prepare_usc import U,K,tables,np,pd
from models import FINAL
from paired import analyze


def score(whole):
    stem='whole' if whole else 'main'
    _,test=tables(whole)
    test['label']=test.class_id.map(dict(enumerate(['forward','left','right','upstairs','downstairs',
                             'run','jump','sit','stand','sleep','elevator up','elevator down'])))
    with np.load(U/f'{stem}_predictions.npz') as z:
        np.testing.assert_array_equal(z['record'],test.record)
        np.testing.assert_array_equal(z['seeds'],FINAL)
        names=z['methods'].tolist()
        pred=z['pred']
    for i,key in enumerate(['known','unseen']):
        methods=dict(zip(names,pred[i]))
        pairs={'diversity':('spread','single'),'labels':('leaf1','shuffle'),
               'all_vs_spread':('leaf1','spread'),'scale200':('leaf1','center200'),
               'scale400':('raw400','center400'),'extra_gyro':('raw400','leaf1')}
        primary=()
        if not whole and key=='unseen':
            chosen=pd.read_csv(U/'selected.csv')
            picked=np.full_like(methods['leaf1'],-1)
            for row in chosen.itertuples():
                take=test.fold.to_numpy()==row.outer
                picked[:,take]=methods[row.selected][:,take]
            assert (picked>=0).all()
            methods['tuned']=picked
            pairs['capacity']=('tuned','leaf1')
            primary=('capacity','diversity')
        summary,effects=analyze(U,stem+'_'+key,test,K,methods,pairs,primary=primary,
                                stratified=False,include_rows=not whole)
        print(stem,key)
        print(summary[['model','macro_f1','accuracy','equal_people_accuracy']].round(3).to_string(index=False))
        print(effects[effects.metric.eq('macro_f1')].round(3).to_string(index=False))


if __name__=='__main__':
    for w in [False,True]: score(w)
