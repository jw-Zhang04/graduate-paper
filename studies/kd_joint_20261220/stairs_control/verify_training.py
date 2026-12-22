"""Fresh optimizer and separate loss implementation for two selected end-to-end paths."""
import math
from student import BASE, OUT, inputs, ce, torch, Student, replay_inputs, F, np, pd, logits
from inner_teacher import DEST


def verify():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d, x, _, test, a, _ = inputs("WISDM")
    h, seed = 0, 9101
    use = d.fold != h
    part = d[use]
    train = ce.worker_args(d.assign(**{"eval": False}), x, {})[0][use]
    held = ce.worker_args(test.assign(**{"eval": False}), a, {})[0][test.fold == h]
    ids, views, rng = replay_inputs(torch.from_numpy(train), h, seed, 600, 5)
    y = torch.from_numpy(part.y.to_numpy())
    weights = torch.from_numpy(ce.weights(part.person.to_numpy(), part.y.to_numpy(), 5).astype("float32"))
    stem = DEST / "outer" / f"fold{h}_{seed}"
    saved = torch.load(stem.with_suffix(".pt"), weights_only=True, map_location="cpu")
    stops = pd.read_csv(DEST / "selected.csv").query("h==0").set_index("arm").step
    audit = []
    with np.load(stem.with_suffix(".npz")) as ref, np.load(DEST / "targets0.npz") as targets:
        for arm in ("E25", "PG50"):
            torch.manual_seed(101 * seed + h)
            net = Student("motion", 5)
            opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
            lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 600, eta_min=0.0003)
            prob = torch.from_numpy(targets[arm[:-2]])
            alpha = int(arm[-2:]) / 100
            for j, index in enumerate(ids):
                expected = 0.0003 + 0.0027 * (1 + math.cos(math.pi * j / 600)) / 2
                assert abs(opt.param_groups[0]["lr"] - expected) < 1e-14
                opt.zero_grad(set_to_none=True)
                torch.set_rng_state(rng[j])
                scores = net(views[j])
                hard = F.cross_entropy(scores, y[index], reduction="none")
                hint = (prob[index] * torch.log_softmax(scores / 2, 1)).sum(1)
                loss = hard * (1 - alpha) - hint * (alpha * 4)
                (loss @ weights[index] / weights[index].sum()).backward()
                opt.step()
                lr.step()
                if j + 1 in (stops[arm], 600):
                    k = f"{arm}_{j+1}"
                    assert all(torch.equal(v, saved[k][p]) for p, v in net.state_dict().items())
                    z = logits(net, torch.from_numpy(held))
                    np.testing.assert_array_equal(z, ref[k])
                    audit.append((h, seed, arm, j + 1, len(saved[k]), len(z), np.max(abs(z - ref[k]))))
    info = pd.DataFrame(audit, columns="h seed arm step state_tensors windows max_abs_logit_error".split())
    info.to_csv(DEST / "fresh_optimizer.csv", index=False)
    print(info.to_string(index=False))


if __name__ == "__main__":
    verify()
