"""Check the fit/held gap on original unaugmented windows, without updating the model."""
from signals import np,pd,torch,Student,inputs,sys,Path,HERE
from mix_fit import ARMS, SEEDS, PLAN
from engine import metrics


@torch.no_grad()
def audit(cache):
    t,raw,e,query = inputs(cache)
    x = torch.tensor(raw[:,:,:3])
    x = (x/x.square().mean((1,2),keepdim=True).sqrt()).transpose(1,2).contiguous()
    net = Student("motion",5).eval()
    logs = []
    for h in range(4):
        keep = t.h.to_numpy()!=h
        fit = t[keep].reset_index(drop=True)
        train = x[keep]
        held = e[e.h==h].reset_index(drop=True)
        for seed in SEEDS:
            source = HERE/"runs"/f"f{h}_{seed}"
            states = torch.load(source.with_suffix(".pt"),map_location="cpu",weights_only=True)
            with np.load(source.with_suffix(".npz")) as saved:
                for case in PLAN:
                    for arm in ARMS:
                        key = case+"_"+arm
                        net.load_state_dict(states[key])
                        z = torch.cat([net(b) for b in train.split(512)]).numpy()
                        for split,d,a in [("fit",fit,z),("held",held,saved[key])]:
                            r = metrics(d,a).groupby("ds")[["F1","acc","NLL"]].mean()
                            logs.append(r.reset_index().assign(split=split,h=h,seed=seed,case=case,arm=arm))
        print("fit audit",h,flush=True)
    rows = pd.concat(logs,ignore_index=True)
    assert len(rows)==360*4*2 and np.isfinite(rows.F1).all()
    rows.to_csv(HERE/"fit_check.csv.gz",index=False)


if __name__=="__main__":
    torch.set_num_threads(1)
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else None)
