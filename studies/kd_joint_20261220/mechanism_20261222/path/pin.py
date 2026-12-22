"""Let exactly one parameter group deviate from the paired, evolving P network."""
from pathlib import Path
import json
import sys
from time import perf_counter

DIR = Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent))
from fit_allocation import setup, batches
from allocation import PANELS, SEEDS, OUT, VIEWS, ce, torch, np, streams
from measure import get_cell
from fit import Student, ReplayDropout, loss, predict


def run(x, train, test, panel, h, seed, dest, root=OUT):
    ids,q,seen,z,_,meta = get_cell(panel,h,seed,root)
    steps = meta["step"]
    k = train.y.nunique()
    init,(batch,view,mask,lr),_ = streams(x,h,seed,steps,k)
    np.testing.assert_array_equal(batch.cpu().numpy().ravel(),ids)
    w = ce.weights(train.person.to_numpy(),train.y.to_numpy(),k)
    weights = torch.tensor(w[ids],device="cuda",dtype=torch.float32)
    y = torch.tensor(train.y.to_numpy()[ids],device="cuda")
    batches = torch.arange(len(ids),device="cuda").reshape_as(batch)
    inputs = (batches,view,mask,lr)
    index,signal,drop,rate = [a[0].clone() for a in inputs]
    params = {a:b.cuda() for a,b in init.state_dict().items()}
    anchor = torch.from_numpy(q["P"]).cuda()
    target = anchor.clone()
    nets,opts,locked = {},{},[]
    for mode in ("P","encoder","head"):
        net = Student("motion",k).cuda()
        net.drop = ReplayDropout(drop)
        nets[mode] = net
        if mode!="P":
            fixed = "head" if mode=="encoder" else "conv"
            base = getattr(nets["P"],fixed)
            block = getattr(net,fixed)
            block.requires_grad_(False)
            locked.extend(zip(block.state_dict().values(),base.state_dict().values(),strict=True))
        opts[mode] = torch.optim.AdamW([a for a in net.parameters() if a.requires_grad],
                                       lr=rate, weight_decay=.01, capturable=True, fused=True)

    def reset(name):
        for mode in nets:
            nets[mode].load_state_dict(params)
            for state in opts[mode].state.values():
                for tensor in state.values():
                    tensor.zero_()
        target.copy_(torch.from_numpy(q[name]))

    def update():
        for mode,net in nets.items():
            opt = opts[mode]
            opt.zero_grad(set_to_none=True)
            teacher = anchor if mode=="P" else target
            value = loss("G2",net(signal),index,y,weights,{"G2":teacher})[0]
            value.backward()
            opt.step()
        # No next forward pass until both restricted blocks and all BN buffers equal P at t+1.
        for frozen,source in locked:
            frozen.copy_(source)

    def trajectory(n,step,check=False):
        for j in range(n):
            for buf,blocks in zip((index,signal,drop,rate),inputs):
                buf.copy_(blocks[j])
            step()
            if check:
                assert all(torch.equal(a,b) for a,b in locked)

    first = h==0 and seed==SEEDS[0]
    reset("V")
    trajectory(steps if first else 3,update,check=first)
    if first:
        eager = {m:{a:b.cpu() for a,b in net.state_dict().items()} for m,net in nets.items()}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        update()
    source = VIEWS if root==OUT else root
    base = torch.load(source/panel/(dest.name+".pt"),map_location="cpu",weights_only=True)[
        "syncPG" if root==OUT else "P"]
    states,outputs = {},{}
    arms = ["E","V",*[a for a in q if a.startswith("R")]]
    for arm in ("P",*arms):
        reset(arm)
        trajectory(steps,graph.replay)
        assert all(torch.equal(a,b) for a,b in locked)
        assert all(torch.equal(v.cpu(),base[a]) for a,v in nets["P"].state_dict().items())
        for m,net in nets.items():
            assert net.conv[1].num_batches_tracked.item()==steps
            assert all(st["step"].item()==steps for st in opts[m].state.values())
            if first and arm=="V":
                assert all(torch.equal(v.cpu(),eager[m][a]) for a,v in net.state_dict().items())
            if arm=="P":
                assert all(torch.equal(v.cpu(),base[a]) for a,v in net.state_dict().items())
                np.testing.assert_array_equal(predict(net,test),z["P"])
                np.testing.assert_array_equal(predict(net,view.flatten(0,1)),seen["P"])
            elif m!="P":
                key = m+"_"+arm
                states[key] = {a:v.cpu() for a,v in net.state_dict().items()}
                outputs[key] = predict(net,test)
                outputs["train_"+key] = predict(net,view.flatten(0,1))
    assert len(states)==2*len(arms)
    torch.save(states,dest.with_suffix(".pt"))
    np.savez(dest.with_suffix(".npz"),**outputs)
    info = dict(panel=panel,h=h,seed=seed,arms=arms,new=len(states),step=steps,eager=first,
                checked_P=True,torch=torch.__version__,gpu=torch.cuda.get_device_name())
    dest.with_suffix(".json").write_text(json.dumps(info,indent=2)+"\n")


def fit_paths(panel,root=OUT,target=DIR/"results"):
    out = target/panel
    out.mkdir(exist_ok=True,parents=True)
    start = perf_counter()
    for h,train,held,x,test in batches(panel):
        for s in SEEDS:
            dest = out/f"fold{h}_{s}"
            if dest.with_suffix(".json").exists():
                assert all(dest.with_suffix(ext).is_file() for ext in (".npz",".pt"))
                continue
            run(x,train,test,panel,h,s,dest,root)
            print(panel,h,s,round(perf_counter()-start,1),flush=True)


if __name__=="__main__":
    setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        for panel in sys.argv[1:] or PANELS:
            fit_paths(panel)
    torch.cuda.synchronize()
