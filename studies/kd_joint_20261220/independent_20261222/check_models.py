"""Score every archived snapshot on CPU and independently replay one PG path on GPU."""
from run_heldout import (MODELS, OUT, N, K, SEEDS, FOLDS, inputs, Student, streams, np, pd, torch)
from torch.nn import functional as F
from fit import ReplayDropout


def replay(ref, t, f, snapshots):
    init, blocks, _ = streams(ref, 0, SEEDS[0], N, K)
    batches, augmented, masks, lr = blocks
    np.testing.assert_array_equal(batches.cpu().numpy().ravel(), f["ids"])
    y = torch.tensor(t.y.to_numpy(), device="cuda")
    n = t.groupby(["person", "y"]).person.transform("size").to_numpy()
    weights = torch.tensor(1. / n, dtype=torch.float32, device="cuda")
    pg = torch.tensor(f["q_PG"], device="cuda").reshape(N, 96, K)
    net = init.cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=lr[0], weight_decay=.01, capturable=True, fused=True)
    for j in range(N):
        opt.param_groups[0]["lr"] = lr[j]
        net.drop = ReplayDropout(masks[j])
        opt.zero_grad(set_to_none=True)
        z = net(augmented[j])
        idx = batches[j]
        hard = F.cross_entropy(z, y[idx], reduction="none")
        soft = -(pg[j] * F.log_softmax(z/2, dim=1)).sum(1)
        w = weights[idx]
        ((w * (.5 * hard + 2 * soft)).sum() / w.sum()).backward()
        opt.step()
        if j + 1 in snapshots:
            for key, v in net.state_dict().items():
                torch.testing.assert_close(v.cpu(), snapshots[j+1]["PG"][key], rtol=0, atol=0)
            print("PG eager matched", j+1, flush=True)


def verify():
    d, test, _, acc = inputs()
    x = acc / np.sqrt(np.mean(acc**2, axis=(1, 2), keepdims=True))
    x = torch.from_numpy(x.transpose(0, 2, 1).copy())
    rows = []
    for h in FOLDS:
        fit, hold = d[d.fold != h], test[test.fold == h]
        ref = x[test.paired.to_numpy()][(d.fold != h).to_numpy()]
        query = torch.cat([x[hold.index.to_numpy()], ref])
        for s in SEEDS:
            path = MODELS / f"fold{h}_{s}"
            snapshots = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
            assert set(snapshots) == {300,600}
            with np.load(path.with_suffix(".npz")) as f:
                if h == 0 and s == SEEDS[0]:
                    replay(ref, fit, f, snapshots)
                for step, states in snapshots.items():
                    assert set(states) == {"CE","E","PG"}
                    for name, state in states.items():
                        net = Student("motion", K).eval()
                        net.load_state_dict(state)
                        assert [int(v) for k, v in state.items() if k.endswith("num_batches_tracked")] == [step]*3
                        with torch.inference_mode():
                            actual = torch.cat([net(b) for b in query.split(512)]).numpy()
                        archived = f[name + ("_300" if step == 300 else "")]
                        np.testing.assert_allclose(archived,actual,atol=2e-5,rtol=1e-6)
                        disagree = (actual.argmax(1)!=archived.argmax(1))
                        rows.append((h,s,name,step,float(abs(actual-archived).max()),
                                     int(disagree[:len(hold)].sum()),int(disagree[len(hold):].sum())))
    table = pd.DataFrame(rows,columns="h seed arm step max_error test_changes fit_changes".split())
    assert len(table) == 144
    print(table.max_error.max(), table[["test_changes", "fit_changes"]].sum())
    table.to_csv(OUT / "checkpoint_audit.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with torch.cuda.stream(torch.cuda.Stream()):
        verify()
