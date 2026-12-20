"""Post hoc diagnostic. Only replace teacher BN running moments, using training data."""
from pathlib import Path
from copy import deepcopy
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"external/har_published"))
import train
from train import torch,np,pd,fit,predict,load,targets,metrics,SEEDS,OUT
from hu import grouped_target


@torch.no_grad()
def refresh(net,x):
    net.eval()
    for i,bn in enumerate(net):
        if not isinstance(bn,torch.nn.BatchNorm1d):
            continue
        sums = torch.zeros_like(bn.running_mean,dtype=torch.float64)
        squares = torch.zeros_like(sums)
        n = 0
        for batch in x.split(256):
            z = net[:i](batch).double()
            assert z.ndim==3
            n += z.shape[0]*z.shape[2]
            sums += z.sum((0,2))
            squares += z.square().sum((0,2))
        mean = sums/n
        var = squares/n-mean.square()
        assert var.min()>=0 and var.isfinite().all()
        bn.running_mean.copy_(mean)
        bn.running_var.copy_(var)


def main():
    train.start = train.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    out = HERE/"results/uci_bn"
    out.mkdir(exist_ok=True,parents=True)
    full = load("train")
    val = torch.isin(full[2],torch.tensor([3,28,29,30],device="cuda"))
    dev,valid = [tuple(x[m] for x in full) for m in (~val,val)]
    curves = []
    for epoch in (25,30):
        teacher,_ = fit("teacher",42,dev,epoch,None,[])
        for status in ("original","refreshed"):
            if status=="refreshed":
                refresh(teacher,dev[0])
            for part,inputs in (("train",dev),("validation",valid)):
                row = (epoch,status,part,*metrics(teacher,inputs))
                print(row,flush=True)
                curves.append(row)
    df = pd.DataFrame(curves,columns=["epoch","bn","split","nll","accuracy"])
    keys = ["epoch","split"]
    devlog = pd.read_csv(OUT/"curves.csv").query("method=='teacher' and n==5902").set_index(keys)
    initial = df[df.bn=="original"].set_index(keys)
    np.testing.assert_allclose(devlog.loc[initial.index,["nll","accuracy"]],initial[["nll","accuracy"]],rtol=1e-6)
    df.to_csv(out/"diagnosis.csv",index=False)
    with np.load(OUT/"predictions.npz") as orig:
        te,se = int(orig["teacher_epoch"]),int(orig["student_epoch"])
        assert te==25 and se==25
        base,_ = fit("teacher",42,full,te,None,[])
        teacher = deepcopy(base)
        refresh(teacher,full[0])
        for x,z in zip(base.parameters(),teacher.parameters(),strict=True):
            assert torch.equal(x,z)
        ref = predict(teacher,full[0])
        hints = targets(ref,full[1])
        hints["Hu"] = grouped_target(ref,*full[1:])
        methods = ["D","H","Hu","E"]
        log = []
        models = [fit(a,s,full,se,hints[a],log)[0] for s in SEEDS for a in methods]
        x,y,u = load("test")
        np.testing.assert_array_equal(orig["teacher_logits"],predict(base,x).cpu().numpy())
        np.testing.assert_array_equal(orig["labels"],y.cpu().numpy())
        np.testing.assert_array_equal(orig["person"],u.cpu().numpy())
        np.testing.assert_array_equal(orig["seeds"],SEEDS)
        assert orig["methods"][0]=="CE"
        z = torch.stack([predict(m,x) for m in models]).cpu().numpy()
        z = np.concatenate([orig["logits"][:,:1],z.reshape(len(SEEDS),len(methods),len(x),6)],axis=1)
        all_methods = ["CE",*methods]
        t = predict(teacher,x).cpu().numpy()
        np.savez_compressed(out/"predictions.npz",logits=z,labels=orig["labels"],person=orig["person"],
                            teacher_logits=t,seeds=SEEDS,methods=all_methods,temperature=1)
        print("accuracy",100*(t.argmax(1)==orig["labels"]).mean(),all_methods,
              100*(z.argmax(-1)==orig["labels"]).mean((0,2)))
    pd.DataFrame(log,columns="n method seed epoch split nll accuracy".split()).to_csv(out/"curves.csv",index=False)


if __name__=="__main__":
    main()
