"""Use the original P6/J loop; modify the classification target only."""
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent/'conditional_kd_20270102'))
from source_trees import RUN as TREES, OUT, cases, stream, torch, base, mech, np, pd, N, LABELS
from fit_pilot import run_pool, prepare
from pilot_inputs import SEEDS

RUN = TREES.parent / D.name
ARMS = ('P6','P6J','H','HJ','D','DJ','HD','HDJ','ShuffleH','Diffuse','HDPerm')


def adjust(z, labels, eye):
    # y is still argmax for both a Prior6 row and a one-hot row.
    q = labels[:,:z.shape[1]]
    true = eye[q.argmax(1)]
    r = z.masked_fill(true.bool(),-torch.inf).argmax(1,keepdim=True)
    d = (z.gather(1,r) - (z*true).sum(1,keepdim=True)).sigmoid()
    amount = q.gather(1,r)*d
    wrong = q*(1-true)
    diffuse = wrong / wrong.sum(1,keepdim=True).clamp_min(1e-7)
    return (q + labels[:,-3:-2]*amount*(true-eye[r[:,0]])
              + labels[:,-2:-1]*amount*(true-diffuse))


def fit(ds,h,seed,stem):
    dest = RUN/f'{stem}.npz'
    if dest.exists():
        return
    d = pd.read_csv(OUT/f'{ds}_d.csv.gz')
    ev = pd.read_csv(OUT/f'{ds}_ev.csv.gz')
    t = d[d.fold!=h].reset_index(drop=True)
    held = ev[ev.fold==h]
    assert set(t.person).isdisjoint(held.person)
    with np.load(OUT/f'{ds}_data.npz') as data:
        x = torch.from_numpy(data['x'][d.fold!=h])
        test = torch.from_numpy(data['query'][ev.fold==h]).cuda()
    init,items,_ = stream(t,x,h,seed)
    with np.load(OUT/f'{stem}_inputs.npz') as src:
        ref,w = prepare(t,src,items[0],seed,h)
        ids = src['ids']
    with np.load(TREES/f'tree_{ds}_{h}.npz') as f:
        for key in ('person','y'):
            np.testing.assert_array_equal(t[key],f[key])
        misses = f['q'].argmax(1)!=f['y']
    rng = np.random.default_rng([14271,h,seed])
    perm = misses.copy()
    for ix in t.groupby(['person','y']).indices.values():
        perm[ix] = rng.permutation(misses[ix])
    k = t.y.nunique()
    targets = {}
    for arm in ARMS:
        key = 'P6Perm' if arm=='HDPerm' else ('P6J' if arm.endswith('J') else 'P6')
        full = ref[key]
        flags = full.new_zeros((*full.shape[:2],2))
        flags[:,:,0] = arm in ('D','DJ','HD','HDJ','HDPerm')
        flags[:,:,1] = arm=='Diffuse'
        packed = torch.cat((full[:,:,:-1],flags,full[:,:,-1:]),dim=2)
        if arm.startswith('H') or arm=='ShuffleH':
            mask = torch.from_numpy((perm if arm=='ShuffleH' else misses)[ids].reshape(N,96))
            packed[:,:,:k][mask] = ref['CE'][:,:,:k][mask]
            assert torch.equal((packed[:,:,:k].amax(2)==1),mask)
        targets[arm] = packed
    eye = torch.eye(k,device='cuda')
    scores,states = run_pool(init,items,targets,w,'both',seed,h,test,ARMS,
                             adjust_target=lambda z,l: adjust(z,l,eye))
    archive = stem if seed in SEEDS else stem+'_more'
    with np.load(OUT/f'{archive}.npz') as prev, np.load(mech.path(ds,h,seed,N,1)) as old:
        for key in ('person','y'):
            np.testing.assert_array_equal(held[key],prev[key])
            np.testing.assert_array_equal(held[key],old[key])
        for key in ('P6','P6J'):
            np.testing.assert_array_equal(scores[key],prev[key])
        np.testing.assert_array_equal(scores['P6'],old['Prior6'])
    torch.save(states,dest.with_suffix('.pt'))
    tmp = dest.with_suffix('.pending.npz')
    np.savez_compressed(tmp,y=held.y.values,person=held.person.values,
                        hard=np.array([misses.mean(),misses[ids].mean(),perm[ids].mean()]),**scores)
    tmp.replace(dest)
    print(stem,'P6/J matched',flush=True)


def check():
    z = torch.tensor([[0.,2.,1.]]).repeat(4,1)
    q = torch.tensor([[.9,.06,.04]]).repeat(4,1)
    q[3] = torch.tensor([1.,0.,0.])
    flags = torch.tensor([[0,0,0],[1,0,0],[0,1,0],[1,0,0]])
    out = adjust(z,torch.cat([q,flags],1),torch.eye(3))
    assert out.min()>=0 and torch.allclose(out.sum(1),torch.ones(4))
    assert torch.equal(out[[0,3]],q[[0,3]]) and out[1,2]==q[1,2]
    assert torch.isclose(out[1,0],out[2,0]) and torch.isclose(out[1,1],q[1,1]*torch.sigmoid(-z[1,1]))
    assert torch.isclose(out[2,1]/out[2,2],torch.tensor(1.5))
    # Branchwise equivalence to a teacher-weighted pairwise logistic loss.
    k = 6
    rng = torch.Generator().manual_seed(29)
    logits = torch.randn(128,k,generator=rng,dtype=torch.double,requires_grad=True)
    eye = torch.eye(k,dtype=logits.dtype)
    y = torch.arange(128)%k
    p = .9*eye[y]+.1*torch.randn(128,k,generator=rng,dtype=logits.dtype).softmax(1)
    p[::3] = eye[y[::3]]
    pack = torch.cat([p,flags[1].expand(len(y),-1)],dim=1)
    target = adjust(logits.detach(),pack,eye)
    r = logits.masked_fill(eye[y].bool(),-torch.inf).argmax(1)
    i = torch.arange(len(y))
    ce = torch.nn.functional.cross_entropy
    pair = p[i,r]*torch.nn.functional.softplus(logits[i,r]-logits[i,y])
    ref = ce(logits,p)+pair.mean()
    grad = torch.autograd.grad
    torch.testing.assert_close(grad(ce(logits,target),logits)[0],grad(ref,logits)[0],atol=1e-12,rtol=1e-12)


if __name__=='__main__':
    check()
    RUN.mkdir(exist_ok=True)
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        for args in cases():
            fit(*args)
    torch.cuda.synchronize()
