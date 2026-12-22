"""One six-axis teacher. No held person enters the optimizer or any model choice."""
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from itertools import combinations
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "selection"))
from run_selection import FOLDS, inputs, ce, scores, torch, F, np, pd
from wisdm_reference import align
from torch import nn

OUT = HERE / "results"
TEACH = OUT / "deep"
MEMBERS = (7301, 7302, 7303)


def augment(x):
    """Rotate the two aligned sensor vectors together, with one shared time warp."""
    n = len(x)
    xyz = x.view(n, 2, 3, 100)
    sample = lambda *shape: torch.rand((n, *shape), device=x.device) * 2 - 1
    axis = F.normalize(torch.randn(n, 1, 3, 1, device=x.device), dim=2)
    theta = sample(1, 1, 1) * (torch.pi / 12)
    c = theta.cos()
    xyz = (
        xyz * c
        + torch.linalg.cross(axis.expand_as(xyz), xyz, dim=2) * theta.sin()
        + axis * (axis * xyz).sum(2, True) * (1 - c)
    )
    x = xyz.view(n, 6, 100)
    pos = (torch.arange(100, device=x.device) - 49.5) * (1 + 0.1 * sample(1)) + 49.5 + 5 * sample(1)
    pos = (99 - (99 - pos.abs()).abs()).unsqueeze(1)
    lo = pos.long().clamp(0, 98).expand_as(x)
    return torch.lerp(x.gather(2, lo), x.gather(2, lo + 1), pos - lo)


def conv(a, b, k, s=1):
    return nn.Sequential(nn.Conv1d(a, b, k, stride=s, padding=k // 2, bias=False), nn.BatchNorm1d(b))


class Residual(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        s = 1 if a == b else 2
        self.proj = nn.Identity() if a == b else conv(a, b, 1, s)
        self.main = nn.Sequential(conv(a, b, 5, s), nn.SiLU(), conv(b, b, 5))

    def forward(self, x):
        return F.silu(self.proj(x) + self.main(x))


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            conv(14, 32, 7, 2),
            nn.SiLU(),
            Residual(32, 32),
            Residual(32, 48),
            Residual(48, 80),
            Residual(80, 80),
        )
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(160, 5))

    def forward(self, x):
        a, g = x.split(3, 1)
        gravity = F.normalize(a.mean(2, keepdim=True), dim=1)

        def parts(v):
            along = (v * gravity).sum(1, keepdim=True)
            across = (v - along * gravity).norm(dim=1, keepdim=True)
            delta = F.pad(v.diff(dim=2).norm(dim=1, keepdim=True), (1, 0))
            return torch.cat([v, v.norm(dim=1, keepdim=True), along, across, delta], 1)

        z = self.body(torch.cat([parts(a / 10.0), parts(g / 3.0)], 1))
        return self.head(torch.cat([z.mean(2), z.amax(2)], dim=1))


@torch.inference_mode()
def predict(net, x):
    net.eval()
    z = torch.cat([net(b) for b in x.split(512)]).cpu().numpy()
    assert np.isfinite(z).all()
    return z


def fit(table, raw, held, member, reference=None, *, fold_size=12, destination=TEACH):
    key = "".join(map(str, held))
    seed = 101 * member + 10 * len(held) + int(key)
    torch.manual_seed(seed)
    fit = ~table.fold.isin(held).to_numpy()
    fit_people = sorted(map(int, table.person[fit].unique()))
    assert len(fit_people) == (4 - len(held)) * fold_size and set(fit_people).isdisjoint(table.person[~fit])
    x = raw[fit].contiguous()
    y = torch.as_tensor(table.y.to_numpy()[fit], device=x.device)
    w = torch.as_tensor(
        ce.weights(table.person.to_numpy()[fit], y.cpu().numpy(), 5), device=x.device, dtype=torch.float32
    )
    w /= w.mean()
    model = Teacher().to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 15 * ((len(x) + 127) // 128), eta_min=0.0002)
    rows = []
    for epoch in range(1, 16):
        model.train()
        order = torch.randperm(len(x), device=x.device)
        for j in order.split(128):
            opt.zero_grad(set_to_none=True)
            z = model(augment(x[j]))
            ce_loss = F.cross_entropy(z, y[j], label_smoothing=0.03, reduction="none")
            (ce_loss * w[j]).mean().backward()
            opt.step()
            decay.step()
        if epoch not in (5, 10, 15):
            continue
        for label, mask in (("fit", fit), ("excluded", ~fit)):
            z = predict(model, raw[mask])
            for u, n, f1, nll, acc in scores(z, table.y.to_numpy()[mask], table.person.to_numpy()[mask]):
                rows.append((key, member, epoch, label, u, n, f1, nll, acc))
    blob = dict(
        excluded=list(held),
        people=fit_people,
        seed=seed,
        member=member,
        state={k: v.cpu() for k, v in model.state_dict().items()},
    )
    path = destination / f"held{key}_{member}"
    torch.save(blob, path.with_suffix(".pt"))
    pred = dict(index=np.flatnonzero(~fit), logits=z)
    if reference is not None:
        ix, aligned = reference
        pred.update(ref_index=ix, ref_logits=predict(model, aligned))
    np.savez_compressed(path.with_suffix(".npz"), **pred)
    df = pd.DataFrame(rows, columns="held member epoch split person n F1 NLL accuracy".split())
    df.to_csv(path.with_suffix(".csv"), index=False)
    return df


def train():
    start = perf_counter()
    TEACH.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    print(
        torch.__version__,
        torch.cuda.get_device_name(),
        sum(v.numel() for v in Teacher().parameters()),
        flush=True,
    )
    table, _, raw, test, a, _ = inputs("WISDM")

    def cuda(arr):
        return torch.from_numpy(arr.transpose(0, 2, 1).copy()).cuda()

    raw = cuda(raw)
    print("verified", len(table), len(test), "windows", flush=True)
    rows = []
    for n in (2, 1):
        if n == 1:
            aligned, valid, _ = align(test, a)
            with np.load(HERE.parent / "selection/results/WISDM/ref_acc.npz") as ref:
                np.testing.assert_array_equal(valid, ref["valid"])
        for held in combinations(FOLDS, n):
            key = "".join(map(str, held))
            reference = None
            if n == 1:
                idx = np.flatnonzero(valid & test.fold.isin(held).to_numpy())
                reference = (idx, cuda(aligned[idx]))
            for member in MEMBERS:
                log = TEACH / f"held{key}_{member}.csv"
                if log.is_file():
                    df = pd.read_csv(log, dtype={"held": str})
                    assert log.with_suffix(".npz").is_file() and log.with_suffix(".pt").is_file()
                else:
                    df = fit(table, raw, held, member, reference)
                rows.append(df)
                print(held, member, len(rows), "/ 30", int(perf_counter() - start), "s", flush=True)
    log = pd.concat(rows, ignore_index=True)
    assert len(log) == 30 * 48 * 3 and not log.duplicated(["held", "member", "epoch", "person"]).any()
    log.to_csv(OUT / "teacher_training.csv", index=False)
    print(log.groupby([log.held.str.len(), "epoch", "split"])[["F1", "NLL"]].mean().round(4))


if __name__ == "__main__":
    train()
