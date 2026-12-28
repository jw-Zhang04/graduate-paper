"""Paired FP32 GPU replay of the original 96-window training stream. No test-based selection."""
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from time import perf_counter
import json
from design import (
    RESULT,
    SEEDS,
    PANELS,
    FOLDS,
    ce,
    pd,
    np,
    torch,
    inputs,
    steps,
    verify_ledger,
    teacher_dir,
    source,
    assign,
)
from run_selection import replay_inputs, Student, loss


class ReplayDropout(torch.nn.Module):
    def __init__(self, mask):
        super().__init__()
        self.mask = mask

    def forward(self, x):
        return x * self.mask if self.training else x


def streams(x, h, s, n, k, *, width=1):
    batches, views, states = replay_inputs(x, h, s, n, k)
    assert batches.unique().numel() == len(x)
    torch.manual_seed(101 * s + h)
    net = Student("motion", k, width=width)
    ones = torch.ones((96, net.head.in_features))
    masks = []
    for state in states:
        torch.set_rng_state(state)
        masks.append(net.drop(ones))
    masks = torch.stack(masks)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 600, eta_min=0.0003)
    lr = []
    for j in range(n):
        lr.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert np.allclose(lr, 0.0003 + 0.00135 * (1 + np.cos(np.arange(n) * np.pi / 600)), atol=1e-14, rtol=0)
    return net, [v.cuda() for v in (batches, views, masks, torch.tensor(lr))], states[0]


@torch.no_grad()
def predict(net, x):
    net.eval()
    z = torch.cat([net(b) for b in x.split(512)]).cpu().numpy()
    assert np.isfinite(z).all()
    net.train()
    return z


def test_grad(cpu, state, args, weights, y, q, tag, criterion=loss):
    ids, views, masks, _ = [v[0].cpu() for v in args]
    w = weights.cpu()
    t = y.cpu()
    target = q.cpu() if q is not None else None
    torch.set_rng_state(state)
    z = cpu(views)
    cost = criterion(tag, z, ids, t, w, {tag: target})[0]
    grad = torch.autograd.grad(cost, tuple(cpu.parameters()))
    return z.detach(), torch.cat([v.flatten() for v in grad])


def solve(x, t, test, h, s, n, Q, verify=False, *, presentations=None, midpoint=None, criterion=loss,
          moments=None, head_inputs=None, observers=None, head_Q=None, width=1):
    k = t.y.nunique()
    init, items, rng = streams(x, h, s, n, k, width=width) if presentations is None else presentations
    first = next(iter(Q))
    tag = "CE" if first == "CE" else "G2"
    q = torch.empty_like(torch.as_tensor(Q[first]), device="cuda") if tag != "CE" else None
    y = torch.tensor(t.y.to_numpy(), device="cuda")
    w = torch.tensor(ce.weights(t.person.to_numpy(), t.y.to_numpy(), k), device="cuda", dtype=torch.float32)
    if presentations is not None:
        # Score each presentation of the same window separately, retaining its original loss weight.
        rows = items[0].flatten()
        y, w = y[rows], w[rows]
        items = [torch.arange(len(rows), device="cuda").reshape_as(items[0]), *items[1:]]
    assert all(a.shape == (len(y), k) for a in Q.values()) if q is not None else Q == {"CE": None}
    if head_Q is not None:
        from train_width import route_gradients
        assert not verify and q is not None and head_Q.keys()==Q.keys()
        assert all(a.shape == Q[key].shape for key,a in head_Q.items())
        head_target = torch.empty_like(q)
    initial = {k: v.cuda() for k, v in init.state_dict().items()}
    net = Student("motion", k, width=width).cuda()
    ids, view, mask, lr = [a[0].clone() for a in items]
    net.drop = ReplayDropout(mask)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, capturable=True, fused=True)
    if head_inputs is not None:
        # A graph capture calls Python hooks only once. Replay the copy on device at each step.
        features = torch.empty((len(ids), net.head.in_features), device="cuda")
        def record_head(module, args):
            if module.training:
                features.copy_(args[0].detach())
        net.head.register_forward_pre_hook(record_head)

    def reset(label):
        net.load_state_dict(initial)
        for state in opt.state.values():
            for tensor in state.values():
                tensor.zero_()
        if q is not None:
            q.copy_(torch.from_numpy(Q[label]))
        if head_Q is not None:
            head_target.copy_(torch.from_numpy(head_Q[label]))

    def update(check_route=False):
        opt.zero_grad(set_to_none=True)
        z = net(view)
        cost = criterion(tag, z, ids, y, w, {tag: q})[0]
        if head_Q is None:
            cost.backward()
        else:
            head_cost = criterion(tag, z, ids, y, w, {tag: head_target})[0]
            route_gradients(net, cost, head_cost, check_route)
        opt.step()
        return z, cost

    def feed(j):
        for buf, blocks in zip((ids, view, mask, lr), items):
            buf.copy_(blocks[j])

    reset(first)
    audit = {}
    for j in range(n if verify else 3):
        feed(j)
        z, cost = update(check_route=head_Q is not None and j==0)
        if verify and j == 0:
            z0, g0 = test_grad(init, rng, items, w, y, q, tag, criterion)
            init.load_state_dict(initial)  # Restore CPU BatchNorm buffers before reusing the schedule.
            g = torch.cat([p.grad.flatten() for p in net.parameters()]).cpu()
            audit["max_logit_error"] = (z.detach().cpu() - z0).abs().max().item()
            audit["relative_grad_error"] = ((g - g0).norm() / g0.norm()).item()
            assert audit["max_logit_error"] < 1e-4 and audit["relative_grad_error"] < 1e-3, audit
    if verify:
        reference = {a: b.cpu().clone() for a, b in net.state_dict().items()}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        _, last = update()
    snapshots, eval_z, train_z = {}, {}, {}
    train = x.cuda() if presentations is None else items[1].flatten(0, 1)
    for label in Q:
        reset(label)
        if head_inputs is not None:
            head_inputs[label] = features.new_empty((n, *features.shape))
        for j in range(n):
            feed(j)
            graph.replay()
            if observers is not None and j + 1 in observers:
                observers[j + 1](label, net)
            if head_inputs is not None:
                head_inputs[label][j].copy_(features)
            if midpoint is not None and j + 1 == n // 2:
                midpoint[label] = {a: b.cpu() for a, b in net.state_dict().items()}
        assert torch.isfinite(last), label
        assert net.conv[1].num_batches_tracked.item() == n, label
        assert all(st["step"].item() == n for st in opt.state.values())
        if moments is not None:
            moments[label] = {
                key: (opt.state[p]["exp_avg"].cpu(), opt.state[p]["exp_avg_sq"].cpu())
                for key, p in net.named_parameters()
            }
        weights = {a: b.cpu() for a, b in net.state_dict().items()}
        if verify and label == first:
            assert all(torch.equal(weights[a], v) for a, v in reference.items())
            audit["matches_eager"] = True
        snapshots[label] = weights
        eval_z[label] = predict(net, test)
        train_z[label] = predict(net, train)
    return snapshots, eval_z, train_z, audit


def run(panel):
    ds = PANELS[panel]
    t0 = perf_counter()
    root = RESULT / panel
    root.mkdir(exist_ok=True, parents=True)
    d, x, _, test, ev, _ = inputs(ds)
    verify_ledger(d, teacher_dir(ds))

    def tensor(table, raw):
        a = ce.worker_args(table.assign(**{"eval": False}), raw, {})[0]
        return torch.from_numpy(a)

    raw = tensor(d, x)
    scoring = tensor(test, ev)
    print(
        panel,
        len(d),
        len(test),
        torch.cuda.get_device_name(0),
        torch.__version__,
        torch.version.cuda,
        flush=True,
    )
    for h in FOLDS:
        i = d.fold.to_numpy() != h
        j = test.fold.to_numpy() == h
        t = d[i].reset_index(drop=True)
        assert set(t.person).isdisjoint(set(test.person[j]))
        source_q = source(panel, t, h)
        ref = raw[i]
        query = scoring[j].cuda()
        stop = steps(ds, h)
        for s in SEEDS:
            path = root / f"fold{h}_{s}"
            marker = path.with_suffix(".json")
            if marker.exists():
                record = json.loads(marker.read_text())
                assert (record["panel"], record["held"], record["seed"], record["step"]) == (
                    panel,
                    h,
                    s,
                    stop,
                )
                assert all(path.with_suffix(end).is_file() for end in [".pt", ".npz", ".csv", ".map.csv"])
                continue
            q, audit, ledger = assign(t, source_q, h, s)
            check = h == 0 and s == SEEDS[0]
            states, z, train_z, diag = solve(ref, t, query, h, s, stop, q, check)
            audit.to_csv(path.with_suffix(".csv"), index=False)
            ledger.to_csv(path.with_suffix(".map.csv"), index=False)
            torch.save(states, path.with_suffix(".pt"))
            np.savez_compressed(
                path.with_suffix(".npz"), **z, **{a + "_train": v for a, v in train_z.items()}
            )
            info = dict(
                panel=panel,
                held=h,
                step=stop,
                seed=s,
                models=list(q),
                train_people=sorted(map(int, t.person.unique())),
                test_people=sorted(map(int, test.person[j].unique())),
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),
                **diag,
            )
            marker.write_text(json.dumps(info, indent=2) + "\n")
            print(panel, h, s, "arms", len(q), "seconds", round(perf_counter() - t0, 1), diag, flush=True)


if __name__ == "__main__":
    import sys

    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with torch.cuda.stream(torch.cuda.Stream()):
        for p in sys.argv[1:] or PANELS:
            run(p)
    torch.cuda.synchronize()
