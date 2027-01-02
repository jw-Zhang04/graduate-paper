"""Post-hoc attribution of top-one flips, grouped by the teacher's allocation relative to LS10."""
from source_trees import D, OUT, LABELS, cases, mech, N, np, pd

rows = []
for ds,h,s,stem in cases():
    with np.load(mech.path(ds,h,s,N,1)) as old, np.load(OUT/f'{stem}_inputs.npz') as src:
        y,per = old['y'],old['person']
        ls,p6 = old['LS10'].argmax(1),old['Prior6'].argmax(1)
        q = src['prior']
    k = len(q)
    dyn = ~np.isin(LABELS[ds],['sit','stand'])
    wrong = ~np.eye(k,dtype=bool)
    assert np.min(abs(q[wrong]-.1/k))>1e-7
    more = q>.1/k
    for person in np.unique(per):
        i = per==person
        # Each subject has equal weight for each true action. A wrong -> wrong switch is neutral.
        w = 100*i/np.bincount(y[i],minlength=k)[y]/k
        total = 0.
        for group,pairs in [('all',wrong),('dynamic',wrong&dyn[:,None]&dyn[None,:])]:
            for high in (True,False):
                tag = pairs & (more==high)
                initial = tag[y,ls]
                final = tag[y,p6]
                fix = w@(initial & (p6==y))
                harm = w@(final & (ls==y))
                rows.append([ds,h,s,person,group,high,100*tag.sum()/pairs.sum(),w@initial,fix,harm,fix-harm])
                if group=='all':
                    total += fix-harm
        np.testing.assert_allclose(total,w@(p6==y)-w@(ls==y),atol=1e-9)

x = pd.DataFrame(rows,columns=['ds','fold','seed','person','pairs','more','pair_share','error','fixed','harmed','net'])
m = x.groupby(['ds','pairs','more'])[['pair_share','error','fixed','harmed','net']].mean()
m['error_share'] = 100*m.error/m.groupby(level=[0,1]).error.transform('sum')
ref = pd.read_csv(D.parent/'coarse_prior_20270102/paired.csv')
rng = np.random.default_rng(20270102)
for ds in ['MOT','WISDM','AICOS']:
    expected = -ref.loc[(ref.pair=='P6-LS10')&(ref.group==ds),'error'].item()
    np.testing.assert_allclose(m.loc[(ds,'all')].net.sum(),expected,atol=1e-7)
    by_person = x[x.ds==ds].groupby(['person','pairs','more']).net.mean().unstack(['pairs','more'])
    n = len(by_person)
    draws = rng.multinomial(n,np.ones(n)/n,10000)/n @ by_person.values
    for key,values in zip(by_person.columns,draws.T):
        m.loc[(ds,*key),['lo','hi']] = np.quantile(values,[.025,.975])
m.to_csv(D/'rivals.csv',float_format='%.7f')
print(m.round(4).to_string())
