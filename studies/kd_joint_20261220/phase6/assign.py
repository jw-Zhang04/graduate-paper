"""Complementary assignment of Hu/Hf at the scoring-fold by action level."""
from intervene import OUT, FIRST, SEEDS, init_workers, worker_args, load_data, shared
from fit import SECOND
from train import run
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd


def allocate(job):
    from train import tensors
    ds,teacher,h,seed = job
    _,y,_,fold,hints,_ = tensors
    use = fold!=h
    q,f,u = hints[teacher,h]
    rng = np.random.default_rng([6803,int(ds=="MOT"),h,seed])
    bits = rng.integers(2,size=(len(np.unique(fold)),q.shape[1]),dtype=np.int8)
    bits[h] = -1
    a = bits[fold[use],y[use].numpy()]
    assert np.isin(a,[0,1]).all()
    # Use the phase-one trainer's extra target slots as A and B, respectively.
    hints[h,] = q
    hints[(h,),"Hf"] = np.where(a[:,None],u,f)
    hints[(h,),"Hu"] = np.where(a[:,None],f,u)
    for chosen in (hints[(h,),"Hf"],hints[(h,),"Hu"]):
        np.testing.assert_array_equal(chosen[np.arange(len(q)),y[use].numpy()],
                                      q[np.arange(len(q)),y[use].numpy()])
        np.testing.assert_allclose(chosen.sum(0),q.sum(0),atol=1e-10,rtol=0)
    rows,values,_ = run(((h,),seed,30),("Hf","Hu"))
    return bits,np.stack([z[1] for z in values]),rows


def train(ds):
    d,waves = load_data(ds)
    pd.testing.assert_frame_equal(d,pd.read_csv(FIRST/"results"/ds/"index.csv"))
    folds = range(d.fold.nunique())
    hints = {}
    for teacher,base,filename in [("tree",FIRST,"targets.npz"),("deep",SECOND,"teachers.npz")]:
        with np.load(base/"results"/ds/filename) as f:
            for h in folds:
                q = f[f"e_{h}"]
                data = d[~d["eval"] & (d.fold!=h)]
                hints[teacher,h] = q,shared(q,data.assign(person=data.fold))[0],shared(q,data)[0]
    args = worker_args(d,waves,hints)
    jobs = [(ds,t,h,seed) for t in ("tree","deep") for h in folds for seed in SEEDS]
    archive = {}
    rows = []
    with ProcessPoolExecutor(4,initializer=init_workers,initargs=args) as pool:
        for job,(bits,z,fit) in zip(jobs,pool.map(allocate,jobs),strict=True):
            _,t,h,seed = job
            assert np.isfinite(z).all()
            np.testing.assert_array_equal(bits,archive.setdefault(f"bits_{h}_{seed}",bits))
            archive[f"{t}_{h}_{seed}"] = z
            for _,_,key,ep,f1,nll in fit:
                rows.append((t,h,seed,{"Hf":"A","Hu":"B"}[key],ep,f1,nll))
            if seed==SEEDS[-1]:
                print(ds,t,h,"done",flush=True)
    np.savez_compressed(OUT/ds/"assignment.npz",**archive)
    pd.DataFrame(rows,columns="teacher h seed arm epoch train_f1 train_nll".split()).to_csv(
        OUT/ds/"assignment_fit.csv",index=False)


if __name__=="__main__":
    for ds in ("USC","MOT"):
        train(ds)
