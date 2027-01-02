"""Paired person-level comparisons of the factorial experiment."""
from rival_metrics import D, RUN, OUT, cases, np, pd, INDEX, METRICS

LIBS = ['MOT','WISDM','AICOS']
SETS = {**{ds:[ds] for ds in LIBS}, 'MW':LIBS[:2]}
PAIRS = """P6-CE P6-LS10 P6J-P6 P6J-P6Perm H-P6 H-ShuffleH D-P6 D-Diffuse HD-P6 HD-D HD-H
HJ-P6J DJ-P6J HDJ-P6J HJ-P6 DJ-P6 HDJ-P6 HDJ-HD HDJ-HDPerm HJ-H DJ-D HDJ-DJ HDJ-HJ
H-P6,HJ-P6J D-P6,DJ-P6J HD-P6,HDJ-P6J D-P6,HD-H DJ-P6J,HDJ-HJ""".split()


def compare():
    people = pd.concat([pd.read_csv(RUN/f'{stem}_people.csv') for *_,stem in cases()])
    assert len(people)==(72*6+22*2)*16 and not people.duplicated(INDEX).any()
    controls = pd.read_csv(OUT/'probe.csv.gz').query("pool=='both'").rename(columns={'net':'method','h':'fold'})
    replay = controls.merge(people,on=INDEX,validate='one_to_one')
    assert len(replay)==94*2*2
    np.testing.assert_allclose(replay.within_x,replay.within_y,atol=2e-4)
    people.to_csv(RUN/'people.csv.gz',index=False)
    methods = {m:t.set_index(INDEX[:-1])[METRICS].sort_index() for m,t in people.groupby('method')}
    av = people.groupby(['ds','method'])[METRICS].mean()
    tabs = [av.loc[libs].groupby('method').mean().assign(group=g) for g,libs in SETS.items()]
    means = pd.concat(tabs).reset_index()
    means.to_csv(D/'means.csv',index=False,float_format='%.7f')
    rng = np.random.default_rng(20270102)
    draws = {}
    for ds in LIBS:
        n = people[people.ds==ds].person.nunique()
        draws[ds] = rng.multinomial(n,np.ones(n)/n,10000)/n

    def diff(pair):
        a,b = pair.split('-')
        return methods[a]-methods[b]

    rows,seeds,changes = [],[],[]
    for name in PAIRS:
        terms = name.split(',')
        d = diff(terms[-1])
        if len(terms)==2:
            d -= diff(terms[0])
        p = d.groupby(level=['ds','person']).mean()
        s = d.groupby(level=['ds','seed']).F1.mean()
        sims = {l:draws[l]@p.loc[l].values for l in LIBS}
        for g,libs in SETS.items():
            est = p.loc[libs].groupby(level=0).mean().mean()
            byseed = s.loc[libs].groupby(level=1).mean()
            assert abs(byseed.mean()-est.F1)<1e-8
            f = p.loc[libs].F1
            if len(terms)==1 and p.loc[libs].within.notna().all():
                more = p.loc[libs].within>1e-7
                changes.append([name,g,len(f),more.sum(),(more & (f>1e-7)).sum(),(more & (f< -1e-7)).sum()])
            interval = np.quantile(np.mean([sims[l] for l in libs],axis=0),[.025,.975],axis=0)
            rows.append([name,g,*est,*interval.T.ravel(),(f>1e-7).sum(),(f< -1e-7).sum(),
                         (byseed>1e-7).sum(),len(byseed)])
            seeds.extend([[name,g,k,v] for k,v in byseed.items()])
    ci = [m+q for m in METRICS for q in ('_lo','_hi')]
    res = pd.DataFrame(rows,columns=['pair','group',*METRICS,*ci,'wins','losses','seed_wins','seeds'])
    ref = pd.read_csv(D.parent/'prior_time_20270102'/'sensitivity.csv')
    for g in ['MOT','WISDM','MW']:
        old = ref.query("stage=='six' and pair=='P6J-P6' and group==@g")
        now = res.query("pair=='P6J-P6' and group==@g")
        np.testing.assert_allclose(now[['F1','NLL']],old[['F1','NLL']],atol=1e-7)
    res.to_csv(D/'comparisons.csv',float_format='%.7f',index=False)
    pd.DataFrame(changes,columns=['pair','group','people','Q2_up','also_F1_up','but_F1_down']).to_csv(
        D/'readout.csv',index=False)
    pd.DataFrame(seeds,columns=['pair','group','seed','F1']).to_csv(D/'seeds.csv',float_format='%.7f',index=False)
    print(means.pivot(index='method',columns='group',values='F1').round(4))
    print(res[res.group=='MW'][['pair','F1','F1_lo','F1_hi','NLL','within','wins','losses','seed_wins']].round(4).to_string(index=False))


if __name__=='__main__':
    compare()
