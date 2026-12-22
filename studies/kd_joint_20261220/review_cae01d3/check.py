"""Recheck the cloud review directly from the existing HAR outputs. No training."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
M = ROOT / 'mechanism_20261222'
OUT = HERE / 'results'
OUT.mkdir(exist_ok=True)
ix = ['h', 'person', 'seed']
trees = ['KU', 'MOT', 'WISDM']
scores, choices = {}, []
for group, panels in [('original', trees + ['strong', 'deep']), ('regroup', trees)]:
    for panel in panels:
        base = M if group == 'original' else M / 'regroup'
        src = (base / 'motion_teacher' if panel == 'strong' else base) / 'results'
        tag = 'MOT' if panel == 'strong' else panel
        a = pd.read_csv(src / tag / 'scores.csv.gz')
        b = pd.read_csv(src / 'response.csv').query('panel == @tag')
        scores[group, panel] = a.groupby(ix + ['branch']).F1.mean().unstack()
        for (h, seed), block in b.groupby(['h', 'seed']):
            r = block.set_index('arm')
            others = r[r.index.str.startswith('R')]
            q = a[(a.h == h) & (a.seed == seed)].pivot(index='person', columns='arm', values='F1')
            f1 = q[['V', *others.index]].mean()
            train = r.loc[f1.index, 'net_B']
            assert train.nlargest(2).is_unique and q[f1.index].notna().all().all()
            pick = train.idxmax()
            higher = train.V > others.net_B
            kl = r.loc['V', 'kl'] > others.kl
            choices.append(dict(group=group, panel=panel, h=h, seed=seed, n=len(q), pick=pick,
                gain_vs_V=f1[pick]-f1.V, best_B=f1[pick]==f1.max(), best_V=f1.V==f1.max(),
                above_B=f1[pick]>f1.mean(), above_V=f1.V>f1.mean(),
                random_best=(f1==f1.max()).mean(), random_above=(f1>f1.mean()).mean(),
                R_only_best=f1[others.net_B.idxmax()]==f1[others.index].max(),
                R_random_best=(f1[others.index]==f1[others.index].max()).mean(),
                rivals=len(others), B_higher=higher.sum(), KL_higher=kl.sum(),
                both_higher=(higher & kl).sum(), H_higher=(r.loc['V','entropy'] > others.entropy).sum()))
choices = pd.DataFrame(choices)
assert len(choices) == 192
choices.to_csv(OUT / 'selection.csv', index=False)

aicos = pd.read_csv(ROOT / 'independent_20261222/results/scores.csv').query("step == 600 and pool == 'test'")
scores['original', 'AICOS'] = aicos.pivot(index=ix, columns='arm', values='F1').rename(columns={'PG':'P'})
# Keep people and seed draws paired across all contrasts and both partitions.
rng = np.random.default_rng(20261222)
def weights(n):
    return rng.multinomial(n, np.ones(n)/n, size=25000)/n

weights(6)  # align draws with the external fixed-mixture table
draws = {}
for p in trees + ['AICOS']:
    people = scores['original', p].index.get_level_values('person')
    draws[p] = weights(people.nunique()), weights(6)
mix = []
for left, right in [('E','P'), ('E','V'), ('V','R'), ('R','P')]:
    for group in ['original', 'regroup', 'regroup-original'] + (['four'] if right == 'P' and left == 'E' else []):
        points, sims, count, down = [], [], 0, 0
        for p in trees + (['AICOS'] if group == 'four' else []):
            s = scores['original' if group == 'four' else group.split('-')[0], p]
            if group == 'regroup-original':
                s = s - scores['original', p]
            x = (s[left]-s[right]).unstack('seed').to_numpy()
            assert np.isfinite(x).all() and x.shape[1] == 6
            people, seeds = draws[p]
            points.append(x.mean())
            sims.append(((people @ x)*seeds).sum(axis=1))
            count += len(x)
            down += (x.mean(axis=1) < -1e-9).sum()
        lo, hi = np.quantile(np.mean(sims, axis=0), [.025, .975])
        mix.append(dict(pair=left+'-'+right, group=group, mean=np.mean(points), lo=lo, hi=hi, n=count, down=down))
mix = pd.DataFrame(mix)
cloud = pd.read_csv(HERE / 'cloud/fixed_mixtures.csv').query("scheme == 'equal_benchmark'").set_index('pair')
for item in mix.itertuples():
    if item.group == ('four' if item.pair == 'E-P' else 'original'):
        expected = cloud.loc[item.pair, ['mean', 'lo', 'hi', 'n', 'down']].to_numpy(float)
        np.testing.assert_allclose([item.mean, item.lo, item.hi, item.n, item.down], expected, atol=1e-9)
mix.to_csv(OUT / 'paired.csv', index=False)

# Count both directions on the same walk windows. Seeds repeat each window six times.
data = pd.read_csv(ROOT / 'selection/results/MOT/evaluation.csv.gz')
folder = M / 'factorial/results/strong'
edges = []
seeds = sorted(scores['original', 'strong'].index.get_level_values('seed').unique())
for h, part in data.groupby('fold'):
    walk = part.y.to_numpy() == 2
    for seed in seeds:
        path = f'fold{h}_{seed}.npz'
        with np.load(folder/'25'/path) as low, np.load(folder/('original' if h == 1 else '50')/path) as high:
            for arm in ['E', 'P']:
                a, b = low[arm].argmax(1)[walk], high[arm].argmax(1)[walk]
                enter, leave = (a != 0) & (b == 0), (a == 0) & (b != 0)
                assert enter.sum() - leave.sum() == (b == 0).sum() - (a == 0).sum()
                edges.append(dict(h=h, seed=seed, arm=arm, decisions=len(a), low=(a==0).sum(), high=(b==0).sum(),
                    correct_to_down=(enter & (a==2)).sum(), other_to_down=(enter & (a!=2)).sum(),
                    down_to_correct=(leave & (b==2)).sum(), down_to_other=(leave & (b!=2)).sum()))
pd.DataFrame(edges).to_csv(OUT / 'walk.csv', index=False)
