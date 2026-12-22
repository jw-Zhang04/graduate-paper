"""Fixed transfer of the WISDM six-axis teacher to the original MotionSense folds."""
from itertools import combinations
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from allocation import ROOT, FOLDS, inputs, ce, torch, np, pd
from teachers import MEMBERS, Teacher, predict, softmax
from deep_fit import augment, F, scores
from fit_allocation import setup

MODELS = HERE/"teachers"
DEST = HERE/"results"


def network():
    net = Teacher()
    net.head[-1] = torch.nn.Linear(160,6)
    return net.cuda()


def tensor(six):
    raw = torch.from_numpy(six.transpose(0,2,1).copy()).cuda()
    raw[:,:3].mul_(9.80665)
    return raw


def model_dir(held):
    assert len(held) in (2,3)
    return MODELS if len(held)==2 else HERE/"choice/teachers"


def fit(d,raw,held,member):
    key = "".join(map(str,held))
    seed = 101*member+10*len(held)+int(key)
    torch.manual_seed(seed)
    trained = ~d.fold.isin(held).to_numpy()
    people = sorted(map(int,d[trained].person.unique()))
    assert len(people)==6*(4-len(held)) and set(people).isdisjoint(d[~trained].person)
    x = raw[trained].contiguous()
    y = torch.as_tensor(d.y.to_numpy()[trained],device=x.device)
    w = torch.as_tensor(ce.weights(d.person.to_numpy()[trained],y.cpu().numpy(),6),
                        device=x.device,dtype=torch.float32)
    w /= w.mean()
    net = network()
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,15*((len(x)+127)//128),eta_min=.0002)
    rows = []
    for epoch in range(1,16):
        net.train()
        for i in torch.randperm(len(x),device=x.device).split(128):
            opt.zero_grad(set_to_none=True)
            z = net(augment(x[i]))
            loss = F.cross_entropy(z,y[i],label_smoothing=.03,reduction="none")
            (loss*w[i]).mean().backward()
            opt.step()
            sched.step()
        if epoch in (5,10,15):
            splits = [("fit",trained)]
            if len(held)==2:
                splits.append(("excluded",~trained))
            for label,flag in splits:
                z = predict(net,raw[flag])
                for values in scores(z,d.y.to_numpy()[flag],d.person.to_numpy()[flag]):
                    rows.append([key,member,epoch,label,*values])
    assert sched.last_epoch==15*((len(x)+127)//128)
    base = model_dir(held)/f"held{key}_{member}"
    torch.save(dict(excluded=held,people=people,seed=seed,member=member,updates=sched.last_epoch,
                    state={a:b.cpu() for a,b in net.state_dict().items()}),base.with_suffix(".pt"))
    if len(held)==2:
        np.savez(base.with_suffix(".npz"),index=np.flatnonzero(~trained),logits=z)
    df = pd.DataFrame(rows,columns="held member epoch split person n F1 NLL accuracy".split())
    df.to_csv(base.with_suffix(".csv"),index=False)
    return df


def ensemble(d,held):
    tag = "".join(map(str,held))
    nets = []
    who = set(d[~d.fold.isin(held)].person)
    assert len(who)==6*(4-len(held)) and who.isdisjoint(d[d.fold.isin(held)].person)
    for m in MEMBERS:
        f = torch.load(model_dir(held)/f"held{tag}_{m}.pt",map_location="cpu",weights_only=True)
        assert tuple(f["excluded"])==held and f["member"]==m and set(f["people"])==who
        net = network()
        net.load_state_dict(f["state"])
        nets.append(net)
    return nets


def soften(z):
    p = softmax(np.asarray(z,dtype=float),axis=2).mean(0)
    return ce.train.soften(p.astype("float32")).astype("float32")


def train():
    MODELS.mkdir(exist_ok=True)
    setup()
    # The underlying WISDM teacher used deterministic cuDNN with TF32 allowed.
    torch.backends.cudnn.allow_tf32 = True
    d,_,six,_,_,_ = inputs("MOT")
    unit = float(np.median(np.linalg.norm(six[d.y==4,:,:3],axis=2)))
    assert .85 < unit < 1.15
    raw = tensor(six)
    print("gravity",unit,"parameters",sum(p.numel() for p in network().parameters()),flush=True)
    rows = []
    start = perf_counter()
    for held in combinations(FOLDS,2):
        key = "".join(map(str,held))
        use = d.fold.isin(held).to_numpy()
        for m in MEMBERS:
            path = MODELS/f"held{key}_{m}.csv"
            log = pd.read_csv(path,dtype={"held":str}) if path.is_file() else fit(d,raw,held,m)
            rows.append(log)
            print(held,m,round(perf_counter()-start,1),flush=True)
        for m,net in zip(MEMBERS,ensemble(d,held),strict=True):
            with np.load(MODELS/f"held{key}_{m}.npz") as saved:
                np.testing.assert_array_equal(saved["index"],np.flatnonzero(use))
                np.testing.assert_array_equal(saved["logits"],predict(net,raw[use]))
    df = pd.concat(rows,ignore_index=True)
    assert len(df)==18*3*24 and not df.duplicated(["held","member","epoch","person"]).any()
    df.to_csv(MODELS/"training.csv",index=False)
    print(df.groupby(["epoch","split"])[["F1","NLL"]].mean().round(5))


if __name__=="__main__":
    train()
