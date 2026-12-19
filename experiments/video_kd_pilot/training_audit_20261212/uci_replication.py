"""Second five-fold participant split, with a matched CE coordinate-rotation check."""
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation

from uci_check import read_split, split, fit, OUT, LOCAL


def rotation_input(raw, scaler, seed):
    rng = np.random.default_rng(seed+70000)
    n = len(raw)
    x = torch.from_numpy(raw).reshape(n,3,3,128)
    mean,sd = [torch.from_numpy(scaler[k]) for k in ("mean","scale")]
    first = True
    def sample():
        nonlocal first
        axis = rng.normal(size=(n,3))
        axis /= np.linalg.norm(axis,axis=1,keepdims=True)
        angle = rng.uniform(-np.pi/12,np.pi/12,size=(n,1))
        r = torch.from_numpy(Rotation.from_rotvec(axis*angle).as_matrix().astype("f4"))
        z = r[:,None]@x
        if first:
            torch.testing.assert_close(z[:20].norm(dim=2),x[:20].norm(dim=2),rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(torch.linalg.det(r[:20]),torch.ones(20),rtol=1e-5,atol=1e-6)
            first = False
        return ((z.reshape(n,9,128)-mean)/sd).float().contiguous()
    return sample


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    x,y,people = read_split("train")
    all_scores,by_person,parts = [],[],[]
    for design, key in (("B",1121221),("A",1121212)):
        groups=np.array_split(np.random.default_rng(key).permutation(np.unique(people)),5)
        cache=LOCAL/f"uci_{design}"
        for f,ids in enumerate(groups):
            tr,va,tx,vx,scaler=split(x,people,ids)
            parts.extend(dict(design=design,fold=f,person=i,n=int((people==i).sum())) for i in ids)
            args=(tx,y[tr],vx,y[va],people[va])
            if design=="B":
                soft,s,b=fit(f,32,"teacher",20261120,*args,cache=cache)
                all_scores.append(s.assign(design=design))
                by_person.append(b.assign(design=design))
            for seed in range(12001,12004):
                arms=("ce","kd","rotate") if design=="B" else ("rotate",)
                for arm in arms:
                    transform=rotation_input(x[tr],scaler,seed) if arm=="rotate" else None
                    _,s,b=fit(f,8,arm,seed,*args,soft if arm=="kd" else None,cache=cache,augment=transform)
                    all_scores.append(s.assign(design=design))
                    by_person.append(b.assign(design=design))
    pd.DataFrame(parts).to_csv(OUT/"replication_people.csv",index=False)
    scores=pd.concat(all_scores)
    subjects=pd.concat(by_person)
    assert len(scores)==(3+5*3*4)*5*2 and len(subjects)==(3+5*3*4)*21
    scores.to_csv(OUT/"replication_scores.csv",index=False)
    subjects.to_csv(OUT/"replication_subjects.csv",index=False)
    print("UCI replication complete",flush=True)


if __name__=="__main__":
    main()
