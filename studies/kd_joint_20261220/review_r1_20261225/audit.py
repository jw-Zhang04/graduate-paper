"""Read R1 data, verify reported effects and compare different seed / swap pairs."""
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, Path as ZipPath
import sys
import numpy as np
import pandas as pd
from scipy.special import log_softmax, softmax

ROOT = Path(__file__).resolve().parent
K = ROOT.parent
P = K / 'mechanism_20261222/projection'
SEEDS = [9101, 9102, 9103, 9201, 9202, 9203]
ARMS = ['M','S','U1','U2','U3','L']
KEY = ['ds','h','phase','lr','person','seed','arm']
DIMS = ['study','phase','lr','ds']


def centered(a, y):
    b = a.copy()
    for label in np.unique(y):
        idx = y == label
        b[...,idx] -= a[...,idx].mean(-1,keepdims=True)
    return b


def others(x):
    # For each seed and swap, exclude both its own seed row and swap column.
    other = x.sum((0,1)) - x.sum(0) - x.sum(1,keepdims=True) + x
    return other/((x.shape[0]-1)*(x.shape[1]-1))


def cross(x):
    return (x*others(x)).mean()


def direct(z, y):
    # z = (seed, original followed by three swaps, window, class)
    def diff(a):
        return a[:,:1] - a[:,1:]
    truth = np.eye(z.shape[-1])[y]
    hit = (z.argmax(-1)==y).astype(float)
    d = diff(hit)
    move = np.abs(d)
    unit = z-z.mean(-1,keepdims=True)
    unit /= np.linalg.norm(unit,axis=-1,keepdims=True)
    margin = (unit*truth).sum(-1) - np.where(truth>0,-np.inf,unit).max(-1)
    np.testing.assert_array_equal(margin>0, hit)
    lp = (log_softmax(z,axis=-1)*truth).sum(-1)
    out = dict(fix=100*(d>0).mean(),harm=100*(d<0).mean(),both=cross(move),
               signed=cross(d),flip=move.mean(),acc=100*d.mean())
    out['windows_flip'] = (move.sum((0,1))>0).sum()
    out['windows_both'] = ((move*others(move)).sum((0,1))>0).sum()
    # Uniformly realign the second comparison within this person and true action.
    # The mean product over all such permutations equals the product of class rates.
    out['realigned'] = cross(move-centered(move,y))
    out['people_both'] = int(out['windows_both']>0)
    direction = np.sign(diff(margin))
    assert (direction[move>0]==d[move>0]).all()
    out['fix_dir'] = ((d>0)*others((direction>0).astype(float))).mean()
    out['harm_dir'] = ((d<0)*others((direction<0).astype(float))).mean()
    out['fix_again'] = cross((d>0).astype(float))
    out['harm_again'] = cross((d<0).astype(float))
    for name,a in [('lp',lp),('margin',margin)]:
        v = centered(diff(a),y)
        out['C_'+name] = cross(v)
        out['G_'+name] = np.mean(v*v)
    return out


def scores(z,y):
    pred = z.argmax(-1)
    k = z.shape[-1]
    cm = np.array([np.bincount(y*k+a,minlength=k*k) for a in pred.reshape(-1,len(y))])
    cm = cm.reshape(*pred.shape[:-1],k,k)
    f1 = (200*cm.diagonal(axis1=-2,axis2=-1)/(cm.sum(-1)+cm.sum(-2))).mean(-1)
    return f1, 100*(pred==y).mean(-1)


def r1(archive, rows, checks):
    def table(path):
        return pd.read_csv(BytesIO((archive/'joint'/path).read_bytes()),compression='gzip' if path.endswith('.gz') else None)
    def arrays(path):
        return np.load(BytesIO((archive/'joint'/(path+'.npz')).read_bytes()),allow_pickle=False)
    folders = table('idx/folds.csv')
    plan = pd.read_csv(P/'boundary/matched/folds.csv')
    pd.testing.assert_frame_equal(folders,plan[plan.ds!='AICOS'].reset_index(drop=True))
    temps = table('results/temperatures.csv').set_index(['ds','h','phase','lr','seed','arm'])
    assert len(temps)==1728 and temps.index.is_unique
    for ds in ['KU','MOT','WISDM']:
        train,ev = [table(f'idx/{ds}_{p}.csv.gz') for p in ('train','evaluation')]
        for f,t in [('train',train),('evaluation',ev)]:
            pd.testing.assert_frame_equal(t,pd.read_csv(K/'selection/results'/ds/(f+'.csv.gz')))
        folds = ev.person.map(folders[folders.ds==ds].set_index('person').fold)
        for h in range(4):
            with arrays(f'targets/{ds}_{h}') as a:
                it,iv,ie,ids,maps = (a[k] for k in ('it','iv','ie','ids','maps'))
                np.testing.assert_array_equal(ie,np.flatnonzero(folds==h))
                roles = [set(t.person.iloc[i]) for t,i in [(train,it),(ev,iv),(ev,ie)]]
                assert sum(map(len,roles))==len(set.union(*roles))==ev.person.nunique()
                gr = train.iloc[it].groupby(['person','y']).ngroup().values
                np.testing.assert_array_equal(gr,a['gr'])
                g = gr[ids]
                assert maps.shape==(3,14400)
                for u in maps:
                    assert np.array_equal(np.sort(u),np.arange(len(ids)))
                    assert (g==g[u]).all() and (ids!=ids[u]).all()
                for s in SEEDS:
                    q = a[f'S_{s}'].astype(float)
                    assert np.min(q)>0 and np.max(abs(q.sum(1)-1))<2e-7
                    means = np.stack([np.bincount(g,col)/np.bincount(g) for col in q.T],1)
                    np.testing.assert_allclose(means,a[f'M_{s}'],atol=1e-7,rtol=0)
            saved = []
            for s in SEEDS:
                with arrays(f'logits/{ds}_{h}_{s}') as a:
                    for key,v in [('it',it),('iv',iv),('ie',ie),('arms',ARMS),('lr',[.003,.0003])]:
                        np.testing.assert_array_equal(a[key],v)
                    assert a['loss'].shape==(2,2,6,150) and a['prefix_loss'].shape==(2,600)
                    saved.append(a['z'])
            held = ev.iloc[ie]
            val = ev.iloc[iv]
            weight = 1/val.groupby('person').person.transform('size').values
            weight /= weight.sum()
            bank = np.stack(saved,axis=2)
            for j,ph in enumerate(['early','late']):
                for l,lr in enumerate(['high','low']):
                    tag = (ds,h,ph,lr)
                    ix = pd.MultiIndex.from_product([[ds],[h],[ph],[lr],SEEDS,ARMS])
                    T = temps.loc[ix,'temperature'].to_numpy().reshape(6,6,1,1)
                    v = bank[j,l,:,:,:len(iv)].astype(float)
                    # Calibration NLL is convex in inverse temperature. Verify its stationary point.
                    grad = (v*(softmax(v/T,axis=-1)-np.eye(v.shape[-1])[val.y])).sum(-1) @ weight
                    assert np.max(abs(grad))<1e-8 and (T>0.05).all() and (T<100).all()
                    z = bank[j,l,:,:,len(iv):].astype(float)
                    truth = np.eye(z.shape[-1])[held.y]
                    lp,cal,shared,common_s = [(log_softmax(a,axis=-1)*truth).sum(-1)
                                              for a in (z,z/T,z/T[:,:1],z/T[:,1:2])]
                    correct = (z.argmax(-1)==held.y.values).astype(float)
                    hard = correct[:,5].sum(0)-correct[:,5]<=2
                    for person,i in held.groupby('person').indices.items():
                        y = held.y.values[i]
                        f1,acc = scores(z[:,:,i],y)
                        loss = -lp[:,:,i].mean(-1)
                        adjusted = -cal[:,:,i].mean(-1)
                        for a,s in enumerate(SEEDS):
                            for b,arm in enumerate(ARMS):
                                checks.append((*tag,person,s,arm,f1[a,b],acc[a,b],loss[a,b],adjusted[a,b]))
                        out = direct(z[:,1:5,i],y)
                        for name,values in [('logp',lp),('correct',correct),('logp_T',cal)]:
                            v = centered(values[:,1:5,i]-values[:,:1,i],y)
                            out.update({f'{name}_C{b}':n for b,n in enumerate(
                                (v.sum(0)**2-(v*v).sum(0)).mean(-1)/30)})
                            out.update({f'{name}_G{b}':n for b,n in enumerate((v*v).mean((0,2)))})
                        for name,a in [('raw',lp),('individual',cal),('shared_M',shared),('shared_S',common_s)]:
                            out[name] = ((a[:,2:5,i].mean(1)-a[:,1,i])*hard[:,i]).mean()
                        rows.append(dict(study='R1',ds=ds,h=h,person=person,phase=ph,lr=lr,
                                         f1=(f1[:,1]-f1[:,2:5].mean(1)).mean(),
                                         vs_LS=(f1[:,1]-f1[:,5]).mean(),hard=hard[:,i].mean(),**out))
    cols = ['f1','acc','nll','nll_T']
    ours = pd.DataFrame(checks,columns=KEY+cols).set_index(KEY).sort_index()
    ref = table('results/scores.csv.gz').set_index(KEY).sort_index()[cols]
    pd.testing.assert_frame_equal(ours,ref,atol=1e-9,rtol=0,check_dtype=False)
    print(len(ours),'scores, max difference', (ours-ref).abs().max().max())

def previous(rows):
    path = P/'pairing'
    original = pd.read_csv(path/'people.csv.gz').set_index(['panel','person','seed','arm']).F1
    for ds in ['KU','MOT','WISDM','AICOS']:
        ev = pd.read_csv(K/'independent_20261222/results/evaluation.csv' if ds=='AICOS'
                         else K/'selection/results'/ds/'evaluation.csv.gz')
        with np.load(P/f'{ds}.npz') as ref, np.load(path/f'{ds}.npz') as six, np.load(path/'sensors'/f'{ds}.npz') as acc:
            for h,t in ev.groupby('fold'):
                for study,target,src,orig,swap in [('P2_3',acc,acc,'orig','Acc'),('P2_6',ref,six,'P2','P2')]:
                    z = np.array([[target[f'fold{h}_{s}_{orig}'],
                                   *(src[f'fold{h}_{s}_swap{j}'] for j in (1,2,3))] for s in SEEDS],float)
                    for person,i in t.groupby('person').indices.items():
                        y = t.y.values[i]
                        f1,_ = scores(z[:,:,i],y)
                        expected = [[original[ds,person,s,a] for a in [swap,'Swap'+study[-1]]] for s in SEEDS]
                        np.testing.assert_allclose(np.c_[f1[:,0],f1[:,1:].mean(1)],expected,atol=1e-7,rtol=0)
                        rows.append(dict(study=study,ds=ds,h=h,person=person,phase='full',lr='original',
                                         f1=(f1[:,0]-f1[:,1:].mean(1)).mean(),**direct(z[:,:,i],y)))


def summary(rows):
    people = pd.DataFrame(rows)
    avg = people.drop(columns=['h','person']).groupby(DIMS).mean().reset_index()
    all_ds = avg.drop(columns='ds').groupby(DIMS[:-1]).mean().reset_index().assign(ds='All')
    a = pd.concat([avg,all_ds],ignore_index=True)
    for name in ['lp','margin']:
        a['direct_'+name] = a['C_'+name]/a['G_'+name]
    a['repeat_pct'] = 100*a.both/a.flip
    a['realigned_pct'] = 100*a.realigned/a.flip
    a['agree_pct'] = 50*(1+a.signed/a.both)
    a['direct_hit'] = a.signed/a.flip
    np.testing.assert_allclose(2*(a.fix_again+a.harm_again),a.both+a.signed)
    for key in ['fix','harm']:
        for field in ['_dir','_again']:
            a[key+field] *= 10000/a[key]
    counts = ['windows_flip','windows_both','people_both']
    totals = people.groupby(DIMS)[counts].sum().reset_index()
    sums = totals.groupby(DIMS[:-1])[counts].sum().reset_index().assign(ds='All')
    a = a.drop(columns=counts).merge(pd.concat([totals,sums]),on=DIMS,validate='one_to_one')
    np.testing.assert_allclose(a.acc,a.fix-a.harm,atol=1e-10)
    np.testing.assert_allclose(a.direct_hit,a.repeat_pct/100*(a.agree_pct/50-1))
    for metric in ('logp','correct','logp_T'):
        ratios = [a[f'{metric}_C{i}']/a[f'{metric}_G{i}'] for i in range(4)]
        a[metric+'_gap'] = ratios[0]-sum(ratios[1:])/3
    for col in ['individual','shared_M','shared_S','raw']:
        a[col] /= a.hard
    return a[DIMS+['logp_gap','logp_T_gap','correct_gap','direct_lp','direct_margin','direct_hit',
                   'repeat_pct','agree_pct','fix','harm','acc','f1','vs_LS','hard','raw','shared_M','shared_S',
                   'individual','fix_dir','harm_dir','fix_again','harm_again','realigned_pct',*counts]]


if __name__=='__main__':
    rows = []
    with ExitStack() as stack:
        path = Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads/HAR_R1_Experiment.zip'
        archive = ZipPath(stack.enter_context(ZipFile(path)))
        r1(archive, rows, [])
        previous(rows)
        result = summary(rows)
        q = result[result.study=='R1'].set_index(['ds','lr','phase'])
        recorded = pd.read_csv(BytesIO((archive/'joint/results/true_minus_shuffle.csv').read_bytes()))
        for metric in ['logp','logp_T','correct']:
            target = recorded[recorded.metric==metric].set_index(['ds','lr','phase']).J
            np.testing.assert_allclose(q[metric+'_gap'],target.loc[q.index],atol=1e-9)
        hard = pd.read_csv(BytesIO((archive/'joint/results/difficulty_diff.csv').read_bytes()))
        ref = hard.query("difficulty=='hard' and ref=='U'").set_index(['ds','lr','phase'])
        np.testing.assert_allclose(q[['raw','individual']],ref.loc[q.index,['nll','nll_T']],atol=1e-9)
    result.to_csv(ROOT/'checks.csv',index=False,float_format='%.10g')
    print(result.query("ds=='All'").round(5).to_string(index=False))
