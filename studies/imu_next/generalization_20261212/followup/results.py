"""Predefined new-target contrasts and descriptive old-sample comparisons."""
from argparse import ArgumentParser
from sample import F,np,pd
from intake import HERE, K
from forests import ARMS,SEEDS
from models import FINAL
from paired import analyze


def summarize(which):
    if which=='usc':
        files=pd.read_csv(HERE/'usc'/'files.csv')
        te=files[(files.part=='test')&(files.include==1)].copy().reset_index(drop=True)
        lookup=pd.read_csv(HERE/'usc'/'main_unseen_classes.csv')
        te['label']=te.class_id.map(dict(zip(lookup.class_id,lookup.label)))
    else:
        te=pd.read_csv(HERE/'fresh.csv' if which=='first' else F/'test.csv')
    key=which+'_budget'
    with np.load(F/f'{key}.npz') as a:
        np.testing.assert_array_equal(a['record'],te.record)
        np.testing.assert_array_equal(a['seeds'],SEEDS)
        assert a['models'].tolist()==list(ARMS)
        methods=dict(zip(ARMS,a['pred']))
    contrasts={'vs_all':('spread','all'),'vs_random':('spread','random'),
               'vs_single':('spread','single'),'random_vs_all':('random','all')}
    primary=('vs_all','vs_random') if which=='second' else ()
    scores,eff=analyze(F,key,te,12 if which=='usc' else K,methods,contrasts,primary=primary,
                     stratified=which!='usc',include_rows=which=='second',seed_ids=SEEDS)
    costs=pd.read_csv(F/(which+'_costs.csv'))
    assert costs.groupby(['fold','seed']).model.nunique().eq(len(ARMS)).all()
    panel=costs.groupby('model').agg(mean_rows_per_forest=('tree_rows','mean'),nodes=('nodes','mean'),
              fit_seconds=('seconds','mean'),median_seconds=('seconds','median'))
    for field in panel.columns:
        panel['relative_'+field]=panel[field]/panel.loc['all',field]
    merged=scores.join(panel,on='model')
    merged.to_csv(F/(which+'_summary.csv'),index=False,float_format='%.10g')
    print(which,merged[['model','macro_f1','accuracy','nodes','fit_seconds','relative_nodes','relative_fit_seconds']].round(3).to_string(index=False))
    print(eff.round(3).to_string(index=False))


def repeat():
    d=pd.read_csv(F/'test.csv')
    with np.load(F/'repeat.npz') as a:
        np.testing.assert_array_equal(d.record,a['record'])
        np.testing.assert_array_equal(FINAL,a['seeds'])
        methods=dict(zip(a['methods'].tolist(),a['pred']))
    contrasts={'capacity':('tuned','leaf1'),'diversity':('spread','single'),
               'more_data':('extra_leaf1','leaf1'),'labels':('leaf1','shuffle')}
    summary,eff=analyze(F,'repeat',d,K,methods,contrasts)
    print(summary[['model','macro_f1','accuracy','supported_f1','equal_people_accuracy']].round(3).to_string(index=False))
    print(eff.round(3).to_string(index=False))


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('stage',choices=['first','second','usc','repeat','all'])
    args=a.parse_args()
    for key in ['first','usc','second','repeat']:
        if args.stage in (key,'all'):
            if key=='repeat': repeat()
            else: summarize(key)
