"""Matched acceleration-only regressions on the cloud development folds."""
import io
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import normalize

D = Path(__file__).resolve().parent
OUT = D.parent / 'runs' / D.name
sys.path.insert(0, str(D.parents[1]))
from base_ce.model import Student, augment
from validation_20261229.collection_check import LABELS

DATA = ('AICOS','MOT','WISDM','KU')
SEEDS = (27011,27012)
LAGS = (1,2,4,6,8)


def meta(z, ds):
    t = pd.read_csv(io.BytesIO(z.read(f'meta/{ds}.csv.gz')), compression='gzip')
    assert t.row.is_unique and t.groupby('person').fold.nunique().eq(1).all()
    return t


def packet(z, name, rows):
    with np.load(io.BytesIO(z.read(name+'.npz')), allow_pickle=False) as f:
        np.testing.assert_array_equal(f['rows'],rows)
        return dict(f)


def parts(t, h):
    train = t.fold.to_numpy()!=h
    groups = np.array_split(np.random.default_rng(36100).permutation(np.unique(t.person[train])), 3)
    for j,people in enumerate(groups):
        test = t.person.isin(people).to_numpy()
        assert not np.any(test & ~train)
        yield j,train & ~test,test
    yield 3,train,~train


def weights(t):
    group = t.groupby(['person','y']).ngroup().to_numpy()
    return 1/np.bincount(group)[group]


def timing(h, q):
    vals = []
    for l in LAGS:
        u = q[:,l:-l]
        left = (u*h[:,:-2*l]).sum(1)
        right = (u*h[:,2*l:]).sum(1)
        vals.append((left-right)/(left+right).clamp_min(1.e-20))
    return torch.stack(vals,1)


def signals(a, g):
    m = a.norm(dim=1)
    h = m[:,1:]*m[:,:-1]
    spin = ((g[:,:,1:]+g[:,:,:-1])*.5).square().sum(1)
    return h,spin


def stats(raw):
    a,g = torch.from_numpy(raw).double().transpose(1,2).split(3,dim=1)
    h,q = signals(a,g)
    m = a.norm(dim=1).numpy()
    m /= np.sqrt((m*m).mean(1,keepdims=True))
    spectrum = abs(np.fft.rfft((m-m.mean(1,keepdims=True))*np.hanning(m.shape[1])))**2
    spectrum[:,0] = 0
    spectrum /= spectrum.sum(1,keepdims=True).clip(1.e-16)
    x = np.c_[np.log(m.mean(1)+1.e-9),np.log(m.std(1)+1.e-9),np.log(abs(np.diff(m)).mean(1)+1.e-9),
              spectrum[:,1:4].sum(1),spectrum[:,4:9].sum(1),
              timing(h, normalize(a,dim=1,eps=1.e-9).diff(dim=2).square().sum(1)).numpy()]
    return x,timing(h,q).numpy()


def regress(x,t,fit,test,seed):
    assert not set(t.person[fit]) & set(t.person[test])
    n,bs = 450,48
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.permutation(np.flatnonzero(fit)) for _ in range(n*bs//fit.sum()+1)])[:n*bs]
    w = torch.tensor(weights(t.iloc[idx]),dtype=torch.float32)
    w /= w.sum()/n
    a,g = x[:,:3],x[:,3:]
    a = a/a.square().mean((1,2),keepdim=True).sqrt()
    def views(v):
        torch.manual_seed(seed)
        return torch.cat([augment(b) for b in v[idx].chunk(30)])
    xb = views(a)
    h,q = signals(xb,views(g))
    shift = torch.tensor(rng.integers(20,80,(len(idx),1)))
    moved = q.gather(1,(torch.arange(q.size(1))[None,:]-shift)%q.size(1))
    np.testing.assert_allclose(moved.double().sum(1),q.double().sum(1),rtol=1e-10)
    out = []
    xb, w, ev = xb.cuda(),w.cuda(),a[test].cuda()
    for spin in (q,moved):
        y = timing(h,spin).cuda()
        mu = w@y/n
        sd = (w@(y-mu).square()/n).sqrt()
        assert sd.min()>0
        target = (y-mu)/sd
        torch.manual_seed(seed+1)
        net = Student('motion',5).cuda()
        opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01,fused=True)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt,n,eta_min=.0003)
        for b,v,goal in zip(xb.split(bs),w.split(bs),target.split(bs)):
            opt.zero_grad(set_to_none=True)
            loss = (v*(net(b)-goal).square().mean(1)).sum()
            loss.backward()
            opt.step()
            sch.step()
        net.eval()
        with torch.inference_mode():
            out.append((torch.cat([net(b) for b in ev.split(512)])*sd+mu).cpu().numpy())
    return np.stack(out)


def main(path):
    from validation_20261229.teachers import load
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    OUT.mkdir(parents=True,exist_ok=True)
    with ZipFile(path) as z:
        for ds in DATA:
            t = meta(z,ds)
            d,raw,*_ = load(ds)
            np.testing.assert_array_equal(t[['person','y','fold']],d.iloc[t.row][['person','y','fold']])
            raw = raw[t.row].astype('float32')
            ax,j = stats(raw)
            x = torch.from_numpy(raw).transpose(1,2).contiguous()
            for h in (1,2,3):
                r = packet(z,f'proxy/{ds}_{h}_target',t.row)
                np.testing.assert_allclose(j,r['truth'],atol=1e-10,rtol=0)
                np.testing.assert_array_equal(t.fold!=h,r['train'])
                dest = OUT/f'{ds}_{h}.npz'
                if dest.exists(): continue
                pred = np.full((2,len(t),5),np.nan)
                for sub,fit,test in parts(t,h):
                    assert np.isnan(pred[:,test]).all()
                    pred[:,test] = regress(x,t,fit,test,80210+h*10+sub)
                assert np.isfinite(pred).all()
                np.savez_compressed(dest,rows=t.row.to_numpy(),ax=ax,sync=pred[0],shift=pred[1])
                print(ds,h,'done',flush=True)


if __name__=='__main__':
    main(sys.argv[1])
