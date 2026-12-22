"""Read fixed WISDM checkpoints. No optimization and no selection on held-out windows."""
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
from fit_direction import (BASE,DEST,PATHS,JOBS,SIGNS,TIMES,Student,ce,dataset,logits,prepare)
import numpy as np
import pandas as pd
import torch

ARMS = ("G2",*SIGNS)
STEPS = tuple("step_"+a for a in SIGNS)
PRED = DEST/"predictions"


def vector(state, names):
    return torch.cat([state["conv."+n].flatten() for n in names]).double()


def derivative(net, x, y, w, b, d):
    """Clean, frozen encoder gradients of CE, scaled teacher tilt and full teacher tilt."""
    net.eval()
    params = tuple(net.conv.parameters())
    total = 0
    for j in range(0,len(x),1024):
        i = slice(j,j+1024)
        z = net(x[i])
        hard = z.detach().softmax(1)-torch.nn.functional.one_hot(y[i],5)
        grads = []
        for k,delta in enumerate((hard,b[i],d[i])):
            g = torch.autograd.grad(z,params,w[i,None]*delta,retain_graph=k<2)
            grads.append(torch.cat([v.flatten() for v in g]).double())
        total = total+torch.stack(grads)
    return total


def local(net, record, x, y, w, b, d):
    names = [n for n,_ in net.conv.named_parameters()]
    for t in (*TIMES,601):
        # Row 601 evaluates the terminal G2 model. There was no step beyond 600.
        net.load_state_dict(record["before"][t] if t<=600 else record["G2"][600])
        hard,scaled,full = derivative(net,x,y,w,b,d)
        directions = {"scaled":scaled,"full":full}
        if t<=600:
            g,p,m = [vector(record[a][t],names) for a in ("G2",*STEPS)]
            directions.update(batch=record["batch_v"][t].double(),adam=(p-m)/2,
                              adam_plus=p-g,adam_minus=m-g)
        for tag,v in directions.items():
            dot = hard@v
            yield (t-1,tag,v.norm().item(),dot.item(),(dot/(hard.norm()*v.norm())).item(),
                   ((scaled@v)/(scaled.norm()*v.norm())).item())


def people(z,y,u,b=None):
    """Person F1 plus action-balanced NLL, top competitor margin and target response."""
    z = z.astype(float)
    label, indices = np.unique(u,return_inverse=True)
    p = z.argmax(1)
    count = np.bincount(indices*25+y*5+p,minlength=25*len(label)).reshape(-1,5,5)
    n = count.sum(2)
    assert n.min()>0
    f1 = 200*(count.diagonal(axis1=1,axis2=2)/(n+count.sum(1))).mean(1)
    true = z[np.arange(len(y)),y]
    nll = np.logaddexp.reduce(z,axis=1)-true
    diff = true-np.where(np.arange(5)==y[:,None],-np.inf,z).max(1)
    response = (b*z).sum(1) if b is not None else np.full(len(y),np.nan)
    def mean(a):
        return (np.bincount(indices*5+y,weights=a).reshape(-1,5)/n).mean(1)
    return np.column_stack((label,n.sum(1),f1,100*mean(p==y),mean(nll),mean(diff),mean(response)))


def measure(job):
    h,seed = job
    name = f"fold{h}_{seed}"
    record = torch.load(PATHS/(name+".pt"),map_location="cpu",weights_only=True)
    x,y,u,w,q,test,ty,tu = dataset(h)
    net = Student("motion",5)
    b = (q["Plus2"]-q["Minus2"])/2
    d = q["U2"]-q["G2"]
    local_rows = [(h,seed,*r) for r in local(net,record,x,y,w/w.sum(),b,d)]
    scores, rows = {}, []
    for arm in (*ARMS,*STEPS):
        for t,params in record[arm].items():
            net.load_state_dict(params)
            for side,v,truth,ids,shift in (("train",x,y.numpy(),u,b.numpy()),("test",test,ty,tu,None)):
                z = logits(net,v)
                if side=="test" and arm in ARMS:
                    scores[arm+"_"+str(t)] = z
                table = people(z,truth,ids,shift)
                rows.extend((h,seed,side,arm,t,*r) for r in table)
    with np.load(BASE/name/"scores.npz") as orig:
        np.testing.assert_array_equal(scores["G2_600"],orig["G2"])
    assert len(scores)==3*(len(TIMES)+1)
    np.savez_compressed(PRED/(name+".npz"), **scores)
    return rows,local_rows


def main():
    start = monotonic()
    args, ledger = prepare()
    pd.testing.assert_frame_equal(ledger,pd.read_csv(DEST/"targets.csv"))
    PRED.mkdir(exist_ok=True)
    rows, grad = [], []
    with ProcessPoolExecutor(6,initializer=ce.init_workers,initargs=args) as pool:
        for j,(res,local_rows) in enumerate(pool.map(measure,JOBS),1):
            rows.extend(res)
            grad.extend(local_rows)
            print(j,"/ 24 checkpoint sets",round(monotonic()-start),"s",flush=True)
    stats = pd.DataFrame(rows,columns="h seed side arm step person n F1 recall CE margin response".split())
    stats[["person","n"]] = stats[["person","n"]].astype(int)
    assert len(stats)==24*48*(3+5*len(TIMES)) and not stats.duplicated(list(stats.columns[:6])).any()
    assert np.isfinite(stats[["F1","recall","CE","margin"]]).all().all()
    assert (stats.response.isna()==(stats.side=="test")).all()
    base = pd.read_csv(BASE/"outer.csv.gz").query("arm=='G2'").assign(side=lambda a:np.where(a.v==-1,"train","test"))
    g = stats.query("arm=='G2' and step==600")
    cols = ["h","seed","side","person"]
    np.testing.assert_allclose(g.set_index(cols).sort_index()[["F1","n"]],
                               base.set_index(cols).sort_index()[["F1","n"]],atol=1e-10,rtol=0)
    stats.to_csv(DEST/"people.csv.gz",index=False,float_format="%.12g")
    local_table = pd.DataFrame(grad,columns="h seed from_step direction norm ce_dot ce_cos scaled_cos".split())
    assert len(local_table)==24*(6*len(TIMES)+2) and np.isfinite(local_table.ce_cos).all()
    local_table.to_csv(DEST/"local.csv",index=False)
    print("Matched",len(g),"original G2 person scores. Saved all trajectories.")


if __name__=="__main__":
    main()
