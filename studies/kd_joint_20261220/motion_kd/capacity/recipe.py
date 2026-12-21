"""Complete the original-width training factorial using the prior synchronized teacher pipeline."""
from concurrent.futures import ProcessPoolExecutor
import sys
import torch
from torch.nn import functional as F
import numpy as np
import pandas as pd

from train_width import FIRST,Student,ce,pools,replay_inputs,route_gradients
from score_width import data
sys.path.insert(0,str(FIRST.parent/"factors"))
from train_views import prepare,teacher_pool,teacher_features,OUT as PREVIOUS

EXTRA = ("LS10","HE25","EH25")+tuple("S"+a+w for w in ("25","50") for a in ("H","E","HE","EH"))
CHECK = {"SH50":"6_same_H","SE50":"6_same_E","SE25":"J2_25_same"}


def fit(job):
    ds,dest,source,h,seeds,stop = job
    acc,labels,person,fold,extra,_ = ce.train.tensors
    use = fold!=h
    gyro = torch.from_numpy(extra["gyro"][use])
    x,y,u = acc[use],labels[use],person[use]
    k = int(y.max())+1
    weight = ce.weights(u,y.numpy(),k)
    w = torch.from_numpy(weight.astype("float32"))
    models,orig = teacher_pool(h,extra["features"],fold,person,labels.numpy(),source=source,axes_list=(6,))
    for seed in seeds:
        path = dest/f"fold{h}_{seed}"
        ix,views,dyn,_ = prepare(x,gyro,y.numpy(),weight,fold[use],h,seed,stop,models)
        batches,replay,states = replay_inputs(x,h,seed,stop,k)
        np.testing.assert_array_equal(batches.numpy().ravel(),ix)
        assert torch.equal(replay,views)
        del replay
        scores = {name:torch.from_numpy(orig[6][name][ix]).view(stop,96,k) for name in "HE"}
        scores.update({"S"+name:torch.from_numpy(dyn[6][name]).view(stop,96,k) for name in "HE"})
        for tag in EXTRA:
            torch.manual_seed(101*seed+h)
            net = Student("motion",k)
            opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,600,eta_min=.0003)
            if tag!="LS10":
                prefix = "S" if tag.startswith("S") else ""
                letters = tag[len(prefix):-2]
                a,b = letters[0],letters[-1]
                alpha = int(tag[-2:])/100
                left,right = scores[prefix+a],scores[prefix+b]
            for j,i in enumerate(batches):
                torch.set_rng_state(states[j])
                opt.zero_grad(set_to_none=True)
                z = net(views[j])
                hard = F.cross_entropy(z,y[i],reduction="none",label_smoothing=.1 if tag=="LS10" else 0.)
                if tag=="LS10":
                    loss = (w[i]*hard).sum()/w[i].sum()
                    loss.backward()
                else:
                    log_s = torch.log_softmax(z/2,1)
                    def total(q):
                        v = (1-alpha)*hard-4*alpha*(q[j]*log_s).sum(1)
                        return (w[i]*v).sum()/w[i].sum()
                    loss = total(left)
                    if a==b:
                        loss.backward()
                    else:
                        route_gradients(net,loss,total(right),j==0)
                opt.step()
                schedule.step()
            assert torch.isfinite(loss)
            if ds=="MOT" and tag in CHECK:
                prior = torch.load(PREVIOUS/path.name/(CHECK[tag]+".pt"),map_location="cpu",weights_only=True)
                assert all(torch.equal(t,prior["state"][key]) for key,t in net.state_dict().items())
            torch.save(dict(arm="motion",classes=k,width=1,ds=ds,condition=tag,seed=seed,step=stop,
                            n=len(y),held=[h],people=np.unique(u).tolist(),state=net.state_dict()),
                       path/f"base_{tag}_{stop}.pt")
        print(ds,h,seed,len(EXTRA),"paired trajectories",flush=True)


if __name__=="__main__":
    ds = sys.argv[1]
    d,raw,dest,source = data(ds)
    if ds=="MOT":
        ix,six = pools.trials("MOT",d,with_gyro=True)
        assert d[ix.columns].equals(ix)
        np.testing.assert_array_equal(raw,six[:,:,:3])
    else:
        six = raw
    # Preserve each original student array. Strides change float32 RMS reduction order.
    assert six.shape==(len(d),100,6)
    info = dict(features=teacher_features(six),gyro=six[:,:,3:].transpose(0,2,1).copy())
    args = ce.worker_args(d.assign(**{"eval":False}),raw,info)
    steps = pd.read_csv(dest/"steps.csv",index_col="fold").common.to_dict()
    jobs = [(ds,dest,source,h,ce.SEEDS[j:j+3],steps[h]) for h in (1,0,2,3) for j in (0,3)]
    with ProcessPoolExecutor(8,initializer=ce.init_workers,initargs=args) as pool:
        list(pool.map(fit,jobs))
