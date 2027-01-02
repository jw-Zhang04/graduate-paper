"""Score fixed arms and the source-only offset controls on identical held windows."""
from source_trees import D, RUN, LABELS, cases, mech, N, np, pd
from scipy.special import log_softmax

METRICS = ['F1','NLL','gait_to_run','run_recall','walk_to_stairs','stairs_to_walk']
SETS = {'MOT':['MOT'],'WISDM':['WISDM'],'MW':['MOT','WISDM'],'AICOS':['AICOS']}


def collect(offset_only=False):
    offsets = pd.read_csv(D/'offset_train.csv').set_index(['ds','fold'],verify_integrity=True)
    rows = []
    for ds,h,seed,stem in cases():
        labels = LABELS[ds]
        run,walk = labels.index('run'),labels.index('walk')
        stairs = [labels.index(x) for x in ['up','down','stairs'] if x in labels]
        k = len(labels)
        with np.load(mech.path(ds,h,seed,N,1)) as old:
            people,y = old['person'],old['y']
            arms = {key:old[key] for key in ['CE','LS10','Prior3','Mass','SFixed6','Prior6']}
        for m in ['MatchP6','MatchTruth']:
            arms[m] = arms['LS10'].astype(float)
            arms[m][:,run] += offsets.loc[(ds,h),m]
        if not offset_only:
            with np.load(RUN/f'{stem}.npz') as new:
                for key,orig in [('person',people),('y',y),('P6',arms['Prior6'])]:
                    np.testing.assert_array_equal(new[key],orig)
                arms.update({key:new[key] for key in new.files if key.endswith(('Plus','Minus'))})
            assert len(arms)==16
        for name,z in arms.items():
            pred = z.argmax(1)
            loss = -log_softmax(z.astype(float),axis=1)[np.arange(len(y)),y]
            for person in np.unique(people):
                i = people==person
                cm = np.bincount(k*y[i]+pred[i],minlength=k*k).reshape(k,k)
                assert cm.sum(1).min()>0
                r = 100*cm/cm.sum(1,keepdims=True)
                f = (200*cm.diagonal()/(cm.sum(1)+cm.sum(0))).mean()
                rows.append([ds,h,seed,person,name,f,loss[i].mean(),r[[walk,*stairs],run].mean(),
                             r[run,run],r[walk,stairs].sum(),r[stairs,walk].mean()])
    df = pd.DataFrame(rows,columns=['ds','fold','seed','person','model',*METRICS])
    assert len(df)==len(arms)*(72*6+22*2) and not df.isna().any().any()
    assert not df.duplicated(['ds','seed','person','model']).any()
    return df


def report(df):
    people = df.groupby(['model','ds','person'])[METRICS].mean()
    byseed = df.groupby(['model','ds','seed']).F1.mean()
    tab = people.groupby(level=[0,1]).mean()
    mw = tab.loc[tab.index.get_level_values(1)!='AICOS'].groupby(level=0).mean().assign(ds='MW')
    means = pd.concat([tab.reset_index(),mw.reset_index()],ignore_index=True)
    control = pd.read_csv(D.parent/'coarse_prior_20270102/means.csv').set_index(['model','group'])
    for a,b in [('CE','CE'),('LS10','LS10'),('Prior6','P6'),('Prior3','P3')]:
        np.testing.assert_allclose(means[means.model==a].set_index('ds').loc[list(SETS),['F1','NLL']],
                                   control.loc[b].loc[list(SETS),['F1','NLL']],rtol=0,atol=1e-7)
    rng = np.random.default_rng(20270102)
    counts = df.groupby('ds').person.nunique()
    boot = {lib:rng.multinomial(n,np.ones(n)/n,10000)/n for lib,n in counts.loc[['MOT','WISDM','AICOS']].items()}
    pairs = [(a,'Prior6') for a in df.model.unique() if a!='Prior6']
    pairs += [('Prior6','LS10'),('MatchP6','LS10'),('MatchTruth','LS10'),('MatchP6','MatchTruth')]
    if 'JointPlus' in df.model.values:
        for suffix in ('Plus','Minus'):
            pairs.extend([('Joint'+suffix,x+suffix) for x in ['Student','Window']])
        pairs.extend([(t+'Plus',t+'Minus') for t in ['Class','Window','Student','Joint']])
    rows,seedrows = [],[]
    for a,b in pairs:
        f = people.loc[a]-people.loc[b]
        s = byseed.loc[a]-byseed.loc[b]
        for g,libs in SETS.items():
            d = f.loc[libs].groupby(level='ds').mean().mean()
            se = s.loc[libs].groupby(level='seed').mean()
            assert abs(d.F1-se.mean())<1e-8
            sims = np.mean([boot[l]@f.loc[l].F1.values for l in libs],axis=0)
            wins = f.loc[libs].F1
            rows.append([a,b,g,*d,*np.quantile(sims,[.025,.975]),(wins>1e-7).sum(),(wins< -1e-7).sum(),
                         (se>1e-7).sum(),len(se)])
            seedrows.extend([[a,b,g,k,v] for k,v in se.items()])
    res = pd.DataFrame(rows,columns=['a','b','ds',*METRICS,'lo','hi','wins','losses','seed_wins','seeds'])
    if 'JointPlus' in df.model.values:
        df.to_csv(RUN/'people.csv.gz',index=False)
        means.to_csv(D/'means.csv',float_format='%.7f',index=False)
        res.to_csv(D/'paired.csv',float_format='%.7f',index=False)
        pd.DataFrame(seedrows,columns=['a','b','ds','seed','F1']).to_csv(D/'seeds.csv',float_format='%.7f',index=False)
    print(means.pivot(index='model',columns='ds',values='F1').round(4))
    print(res[res.ds=='MW'].drop(columns=['ds','walk_to_stairs','stairs_to_walk']).round(4).to_string(index=False))


if __name__=='__main__':
    report(collect())
