"""Differentiable finite AdamW step and evaluation on different people."""
from copy import deepcopy
import numpy as np
import torch
from torch.func import functional_call

STEP = 301
LR = 0.00165  # Cosine schedule at update index 300 (zero based).


def score(net, params, sample):
    x, labels, members = sample
    z = functional_call(net, params, (x,)).double()
    probs = z.softmax(1)
    hard = (z.argmax(1, keepdim=True) == torch.arange(z.size(1), device=z.device)).to(z.dtype)
    counts = members @ labels

    def macro(pred):
        return (2 * (members @ (pred * labels)) / (counts + members @ pred)).mean()

    return torch.stack([macro(probs), macro(hard)])


def adamw(theta, first, second, grad):
    m = 0.9 * first + 0.1 * grad
    v = 0.999 * second + 0.001 * grad.square()
    # At an unused coordinate both moments and the gradient can be exactly zero.
    denom = (v.clamp_min(torch.finfo(v.dtype).tiny) / (1 - 0.999**STEP)).sqrt() + 1e-8
    return theta * (1 - LR * 0.01) - (LR / (1 - 0.9**STEP)) * m / denom


class Update:
    def __init__(self, net, moments):
        self.net = net.eval()
        self.params = dict(net.named_parameters())
        self.names = list(self.params)
        self.sizes = [p.numel() for p in self.params.values()]
        self.theta = torch.cat([p.detach().flatten() for p in self.params.values()])
        self.moments = [
            torch.cat([moments[n][i].flatten() for n in self.names]).to(self.theta) for i in range(2)
        ]

    def unpack(self, flat):
        return {key: t.view_as(self.params[key]) for key, t in zip(self.names, flat.split(self.sizes))}

    def start(self, x, w, ls, judge):
        self.z = self.net(x)
        self.w = torch.as_tensor(w / w.sum(), device=x.device, dtype=x.dtype)[:, None]
        self.prob = self.z.detach().softmax(1)
        q = torch.as_tensor(ls, device=x.device, dtype=x.dtype).requires_grad_()
        state = self.step(q, True)
        values = score(self.net, state, judge)
        derivative = torch.autograd.grad(values[0], q, retain_graph=True)[0]
        return (derivative / self.w).detach(), {n: p.detach() for n, p in state.items()}, values.detach()

    def step(self, q, create=False):
        # CE is linear in its target. The same source activations serve every candidate.
        grad = torch.autograd.grad(
            self.z,
            tuple(self.params.values()),
            self.w * (self.prob - q),
            retain_graph=True,
            create_graph=create,
        )
        g = torch.cat([v.flatten() for v in grad])
        return self.unpack(adamw(self.theta, *self.moments, g))

    def verify(self, x, q, target):
        # Compare the functional update with a separate optimizer, including decay and bias corrections.
        model = deepcopy(self.net)
        opt = torch.optim.AdamW(
            model.parameters(), lr=LR, weight_decay=0.01, fused=x.is_cuda, foreach=False
        )
        m, v = map(self.unpack, self.moments)
        for name, p in model.named_parameters():
            opt.state[p].update(
                step=torch.tensor(float(STEP - 1), device=x.device),
                exp_avg=m[name].clone(),
                exp_avg_sq=v[name].clone(),
            )
        loss = -(q * model(x).log_softmax(1) * self.w).sum()
        loss.backward()
        opt.step()
        gap = max((p - target[n]).abs().max().item() for n, p in model.named_parameters())
        assert gap < 2e-6, gap
        return gap


def check():
    torch.manual_seed(112)
    torch.set_num_threads(1)
    net = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.Tanh(), torch.nn.Linear(6, 3)).double()
    moments = {
        n: (torch.randn_like(p) * 0.01, torch.rand_like(p) * 0.002) for n, p in net.named_parameters()
    }
    run = Update(net, moments)
    x = torch.randn(9, 4, dtype=torch.double)
    y = torch.arange(9) % 3
    w = np.arange(1, 10, dtype=float)
    q = 0.9 * torch.eye(3, dtype=x.dtype)[y] + 0.1 / 3
    val = (
        torch.randn_like(x),
        torch.eye(3, dtype=x.dtype)[y],
        torch.eye(3, dtype=x.dtype).repeat_interleave(3, 1),
    )
    derivative, state, _ = run.start(x, w, q.clone(), val)
    run.verify(x, q, state)
    shift = torch.randn_like(q)
    shift -= shift.mean(1, keepdim=True)
    eps = 1e-4
    v = [score(net, run.step(q + a * shift), val)[0].item() for a in (-eps, eps)]
    expected = (derivative * shift * run.w).sum().item()
    assert abs(expected) > 1e-8
    np.testing.assert_allclose((v[1] - v[0]) / (2 * eps), expected, rtol=2e-6, atol=1e-10)
    print("AdamW state, full step and central directional derivative passed", expected)


if __name__ == "__main__":
    check()
