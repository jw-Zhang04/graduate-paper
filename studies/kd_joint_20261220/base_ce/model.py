"""Three-axis, 100-sample HAR student. Input to forward is RMS-normalized N,C,T."""
import torch
from torch import nn
from torch.nn import functional as F


class Student(nn.Module):
    def __init__(self, arm, classes, *, width=1):
        super().__init__()
        self.motion = arm == "motion"
        widths = [5, *(int(width*n) for n in (16, 24, 32))] if self.motion else [3, 12, 24]
        layers = []
        for i, (a, b) in enumerate(zip(widths, widths[1:])):
            k = 5 if i else 7
            layers.extend([nn.Conv1d(a, b, k, 2, k // 2, bias=False), nn.BatchNorm1d(b), nn.ReLU()])
        self.conv = nn.Sequential(*layers)
        self.drop = nn.Dropout(0 if arm == "plain" else .15)
        self.head = nn.Linear(2 * widths[-1], classes)

    def forward(self, x):
        if self.motion:
            # Derived only from acceleration. Both norms are invariant to a constant rotation.
            delta = F.pad(x.diff(dim=2).norm(dim=1, keepdim=True), (1, 0))
            x = torch.cat([x, x.norm(dim=1, keepdim=True), delta], dim=1)
        a = self.conv(x)
        return self.head(self.drop(torch.cat([a.mean(2), a.amax(2)], dim=1)))


def augment(x):
    # One random rigid rotation per window, followed by mild time resampling within that window.
    b, _, t = x.shape
    axis = F.normalize(torch.randn(b, 3, 1), dim=1)
    theta = torch.empty(b, 1, 1).uniform_(-torch.pi / 18, torch.pi / 18)
    c = theta.cos()
    x = x*c + torch.linalg.cross(axis, x, dim=1)*theta.sin() + axis*(axis*x).sum(1, True)*(1-c)
    center = (t-1)/2
    pos = (torch.arange(t)-center) * torch.empty(b, 1).uniform_(.9, 1.1)
    pos += center + torch.empty(b, 1).uniform_(-5, 5)
    pos = (t-1 - (t-1-pos.abs()).abs()).unsqueeze(1)
    lo = pos.long().clamp(0, t-2).expand_as(x)
    return torch.lerp(x.gather(2, lo), x.gather(2, lo+1), pos-lo)


def load(path):
    info = torch.load(path, map_location="cpu", weights_only=True)
    net = Student(info["arm"], info["classes"], width=info.get("width", 1))
    net.load_state_dict(info.pop("state"))
    return net.eval(), info


@torch.inference_mode()
def predict(net, raw):
    """Return logits in dataset y order for a batch of raw [N,100,3] accelerometer windows."""
    x = torch.as_tensor(raw, dtype=torch.float32)
    if x.ndim != 3 or x.shape[1:] != (100, 3):
        raise ValueError("Expected [N,100,3] acceleration windows")
    scale = x.square().mean((1, 2), keepdim=True).sqrt()
    if not (torch.isfinite(scale) & (scale > 0)).all():
        raise ValueError("Each acceleration window needs finite, positive RMS")
    return net((x/scale).transpose(1, 2).contiguous())
