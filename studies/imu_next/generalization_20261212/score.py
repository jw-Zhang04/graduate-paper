"""Read outer predictions and test labels for scoring only."""
from intake import HERE, K
from models import np, pd, FINAL
from paired import analyze


def predictions(d,key):
    with np.load(HERE/f'pred_{key}.npz') as z:
        np.testing.assert_array_equal(z['record'],d.record)
        np.testing.assert_array_equal(z['seeds'],FINAL)
        keep=z['keep']
        mask=d.forward.to_numpy()==1 if key=='forward' else np.ones(len(d),bool)
        np.testing.assert_array_equal(keep,mask)
        pred=z['pred']
        assert (pred[:,:,~keep]==-1).all()
        return {name:p[:,keep] for name,p in zip(z['methods'].tolist(),pred)}


def compare():
    d=pd.read_csv(HERE/'fresh.csv')
    lhs=predictions(d,'unseen')
    rhs=predictions(d,'expanded')
    all_models={**lhs,**{'extra_'+name:pred for name,pred in rhs.items()}}
    timed=predictions(d,'forward')
    common={'capacity':('tuned','leaf1'),'diversity':('spread','single'),
            'training_labels':('leaf1','shuffle'),'movement_scale':('native','leaf1'),
            'no_latitude':('no_lat','leaf1'),'all_vs_spread':('leaf1','spread'),
            'fixed_leaf5':('leaf5','leaf1'),'fixed_leaf20':('leaf20','leaf1'),
            'simple_linear':('linear','leaf1')}
    ext={'more_data':('extra_leaf1','leaf1'),'more_tuned':('extra_tuned','tuned'),
         'both':('extra_tuned','leaf1'),'extra_capacity':('extra_tuned','extra_leaf1'),
         'extra_labels':('extra_leaf1','extra_shuffle')}
    primary=('capacity','diversity','more_data')
    for prefix,dd,methods,pairs,pr,rows in [
        ('unseen',d,all_models,{**common,**ext},primary,True),
        ('forward',d[d.forward==1].reset_index(drop=True),timed,common,(),True),
        ('old_bout_free',d[d.clean_bout==1],{k:v[:,d.clean_bout==1] for k,v in all_models.items()},
          {**common,**ext},(),False),
        ('forward_bout_free',d[(d.forward==1)&(d.clean_bout==1)],
          {k:v[:,d.loc[d.forward==1,'clean_bout'].to_numpy()==1] for k,v in timed.items()},common,(),False)]:
        result,eff=analyze(HERE,prefix,dd,K,methods,pairs,primary=pr,include_rows=rows)
        print(prefix,len(dd),dd.person.nunique(),dd.class_id.nunique())
        if rows:
            print(result[['model','macro_f1','accuracy','supported_f1','equal_people_accuracy']].round(3).to_string(index=False))
        print(eff[eff.comparison.isin(list(primary)+['training_labels','both'])].drop(columns=['lhs','rhs']).round(3).to_string(index=False))
    # The same strict forward targets evaluated with and without training on this person.
    # The two regimes use different numbers of training people and should not be called causal.
    ix=d.forward.eq(1).to_numpy()
    paired={'known':timed['leaf1'],'held':lhs['leaf1'][:,ix],
            'expanded_held':all_models['extra_leaf1'][:,ix],'tuned_known':timed['tuned'],
            'tuned_held':lhs['tuned'][:,ix]}
    analyze(HERE,'same_targets',d[ix],K,paired,{'known_minus_held':('known','held'),
            'tuned_known_minus_held':('tuned_known','tuned_held'),
            'more_data':('expanded_held','held')},include_rows=False)


if __name__=='__main__':
    compare()
