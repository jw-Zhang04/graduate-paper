"""Check model replays, classification and source-fitted timing readout."""
from rival_train import D, RUN, ARMS, OUT, np, pd, LABELS, torch, base, cases, SEEDS, mech, N
from pilot_inputs import vt
from fit_pilot import features
from heads import quality, weights
from scipy.special import log_softmax
from threadpoolctl import threadpool_limits

INDEX = ['ds','fold','seed','person','method']
METRICS = ['F1','NLL','walk_error','reverse_error','walk_recall','stairs_recall','fix','harm','within']


@torch.inference_mode()
def measure(ds,h,s,stem):
    path = RUN/f'{stem}_people.csv'
    if path.exists():
        return
    lab = LABELS[ds]
    k = len(lab)
    walk = lab.index('walk')
    rival = lab.index('stairs' if ds=='WISDM' else 'down')
    stairs = [lab.index(a) for a in ['up','down','stairs'] if a in lab]
    d = pd.read_csv(OUT/f'{ds}_d.csv.gz')
    tr = d.fold.to_numpy()!=h
    ev = pd.read_csv(OUT/f'{ds}_ev.csv.gz')
    with np.load(OUT/f'{ds}_data.npz') as src:
        x = torch.from_numpy(src['x']).cuda()
        query = torch.from_numpy(src['query'][ev.fold==h]).cuda()
        j = src['J'].astype(float)
    w = weights(d[tr])
    w /= w.sum()
    def norm(a):
        m = w@a[tr]
        sd = np.sqrt(w@((a[tr]-m)**2))
        return (a-m)/np.where(sd>1e-8,sd,1)
    j = norm(j)
    groups = {p:[g.index[g.y==c].to_numpy() for c in [walk,*stairs]]
              for p,g in d[~tr].groupby('person')}
    with np.load(RUN/f'{stem}.npz') as f:
        y, people = f['y'], f['person']
        scores = {a:f[a] for a in ARMS}
    assert set(groups)==set(people) and set(people).isdisjoint(d[tr].person)
    for key,arr in [('y',y),('person',people)]:
        np.testing.assert_array_equal(ev[ev.fold==h][key],arr)
    states = torch.load(RUN/f'{stem}.pt',map_location='cpu',weights_only=True)
    ctrl = stem if s in SEEDS else stem+'_controls'
    with np.load(OUT/f'{ctrl}.npz') as f:
        np.testing.assert_array_equal(f['y'],y)
        np.testing.assert_array_equal(f['person'],people)
        scores['P6Perm'] = f['P6Perm']
    states['P6Perm'] = torch.load(OUT/f'{ctrl}.pt',map_location='cpu',weights_only=True)['P6Perm']
    with np.load(mech.path(ds,h,s,N,1)) as old:
        scores.update({a:old[a] for a in ['LS10','CE','Prior3','SFixed6']})
    net = vt.Student('motion',k)
    net.aux = torch.nn.Linear(64,5)
    net.cuda().eval()
    rows = []
    for a,z in scores.items():
        if a in states:
            net.load_state_dict(states[a])
            replay = torch.cat([net.head(features(net,u,'both')) for u in query.split(512)])
            np.testing.assert_array_equal(replay.cpu().numpy(),z)
            latent = torch.cat([features(net,u,'both') for u in x.split(512)]).cpu().numpy()
            z64 = norm(latent.astype(float))
            mat = z64[tr].T*w
            pred = z64@np.linalg.solve(mat@z64[tr]+.05*np.eye(64),mat@j[tr])
        guess = z.argmax(1)
        correct = scores['P6'].argmax(1)==y
        nll = -log_softmax(z.astype(float),axis=1)[np.arange(len(y)),y]
        for p,g in groups.items():
            i = people==p
            cm = np.bincount(k*y[i]+guess[i],minlength=k*k).reshape(k,k)
            n = cm.sum(1)
            assert n.min()>0
            r = 100*cm/n[:,None]
            ok = guess[i]==y[i]
            scale = 100/(k*n[y[i]])
            f1 = (200*cm.diagonal()/(n+cm.sum(0))).mean()
            rows.append([ds,h,s,p,a,f1,nll[i].mean(),r[walk,rival],r[rival,walk],r[walk,walk],
                         r.diagonal()[stairs].mean(),scale[~correct[i]&ok].sum(),scale[correct[i]&~ok].sum(),
                         quality(j,pred,g)[1] if a in states else np.nan])
    table = pd.DataFrame(rows,columns=INDEX+METRICS)
    assert table[METRICS[:-1]].notna().all().all()
    assert table.within.notna().eq(table.method.isin(states)).all()
    table.to_csv(path,index=False)
    print(stem,'12 models replayed',flush=True)


if __name__=='__main__':
    base.setup()
    with threadpool_limits(limits=1):
        for args in cases():
            if (RUN/(args[-1]+'.npz')).exists():
                measure(*args)
