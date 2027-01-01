"""Offline quantization-aware distillation for both pruned rz20 actors.
Use --data with the private recording layout or run the default synthetic example.
"""

import os

for k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[k] = "1"
import argparse
import copy
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent

KEYS = ("fc1", "fc2", "out")


def load(role, src):
    return (
        dict(np.load(src / "models" / (role + "_folded_fp32.npz"))),
        dict(np.load(src / "calibration" / (role + "_calibration.npz"))),
    )


def split(d):
    seed = d["episode_seed"]
    if seed.ndim != 1 or seed.dtype.kind not in "iu":
        raise ValueError("Expected a vector of integer episode IDs")
    return {
        name: np.flatnonzero(c)
        for name, c in [
            ("train", seed % 10 < 8),
            ("dev", seed % 10 == 8),
            ("test", seed % 10 == 9),
        ]
    }


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


class SpeedHead(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.fast = "speed_table" in a
        for k in (
            "speed_log_gain",
            "speed_bias",
            "speed_top_gain",
            "speed_top_knee",
            "speed_table",
        ):
            self.register_buffer(
                k,
                torch.tensor(
                    a.get(k, np.zeros(128 if k == "speed_table" else (), np.float32)),
                    dtype=torch.float32,
                ),
            )

    def forward(self, z, obs):
        m = z[:, 1]
        speed = self.speed_log_gain.exp() * m + self.speed_bias
        if self.fast:
            phase = torch.remainder(
                torch.atan2(obs[:, 400], obs[:, 408]) / (2 * math.pi), 1.0
            )
            u = phase * 128
            base = torch.floor(u)
            f = u - base
            i = base.long() % 128
            tab = self.speed_table[i] * (1 - f) + self.speed_table[(i + 1) % 128] * f
            speed = speed + (self.speed_top_gain + tab).clamp(min=0.0) * F.relu(
                m - self.speed_top_knee
            )
        return torch.stack([z[:, 0], speed.clamp(-1.0, 1.0)], 1)


def ste(z):
    return z + (z.round() - z).detach()


class LearnedLayer(nn.Module):
    def __init__(self, w, b, first):
        super().__init__()
        self.w = nn.Parameter(w.clone())
        self.b = nn.Parameter(b.clone())
        self.log_gain = nn.Parameter(torch.zeros_like(b))
        self.register_buffer("step", w.abs().amax(1).clamp_min(1e-8) / 127)
        self.den = 127 if first else 255

    def codes(self):
        w = ste((self.w / self.step[:, None]).clamp(-127, 127))
        s = self.step * self.log_gain.exp()
        b = ste(self.b / (s / self.den))
        return w, b, s

    def forward(self, x):
        w, b, s = self.codes()
        q = ste((x * self.den).clamp(-128 if self.den == 127 else 0, self.den))
        # FP32 emulation is exact for these integer dot products below 2**24.
        return (F.linear(q, w) + b) * (s / self.den)


class Student(nn.Module):
    def __init__(self, m, cal):
        super().__init__()
        self.register_buffer("index", torch.tensor(m["input_index"], dtype=torch.long))
        x = cal
        d = x.abs().amax(0).clamp_min(1e-6)
        self.register_buffer("div", d)
        self.layers = nn.ModuleList()
        for i, key in enumerate(KEYS):
            w = torch.tensor(m[key + "_weight"])
            b = torch.tensor(m[key + "_bias"])
            x = F.linear(x, w, b)
            if i < 2:
                x = x.relu()
                nd = x.amax(0).clamp_min(1e-6)
            else:
                nd = torch.ones(2)
            # Fold the inverse scaling into the next weight matrix before quantization.
            self.layers.append(
                LearnedLayer(w * d[None, :] / nd[:, None], b / nd, i == 0)
            )
            d = nd
        self.head = SpeedHead(m)

    def forward(self, obs):
        x = obs.index_select(1, self.index) / self.div
        for i, layer in enumerate(self.layers):
            x = layer(x)
            x = x.relu() if i < 2 else x.tanh()
        return self.head(x, obs)

    @torch.no_grad()
    def pack(self, m):
        arr = {"index": self.index.numpy(), "div": self.div.numpy()}
        arr.update({k: v for k, v in m.items() if k.startswith("speed_")})
        for key, layer in zip(KEYS, self.layers):
            w, b, s = layer.codes()
            assert torch.isfinite(s).all() and (s > 0).all()
            assert (w.abs().sum(1) * 255 + b.abs()).max() < 2**24
            arr[key + "_w"] = w.to(torch.int8).numpy()
            arr[key + "_b"] = b.to(torch.int32).numpy()
            arr[key + "_s"] = s.numpy()
        return arr


class IntLayer(nn.Module):
    def __init__(self, a, k, first):
        super().__init__()
        for key in ["w", "b", "s"]:
            self.register_buffer(key, torch.tensor(a[k + "_" + key]))
        self.den = 127 if first else 255

    def forward(self, x):
        if self.den == 127:
            q = (x * 127).round().clamp(-128, 127).to(torch.int8).int()
        else:
            q = (x * 255).round().clamp(0, 255).to(torch.uint8).int()
        acc = torch.matmul(q, self.w.int().t()) + self.b
        return acc.float() * (self.s / float(self.den))


class IntegerActor(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.register_buffer("index", torch.tensor(a["index"]))
        self.register_buffer("div", torch.tensor(a["div"]))
        self.fc1 = IntLayer(a, "fc1", True)
        self.fc2 = IntLayer(a, "fc2", False)
        self.out = IntLayer(a, "out", False)
        self.head = SpeedHead(a)

    def forward(self, obs):
        x = obs.index_select(1, self.index) / self.div
        x = self.fc1(x).relu()
        x = self.fc2(x).relu()
        z = self.out(x).tanh()
        return self.head(z, obs)


def stats(p, y):
    a = (p - y).abs()
    return dict(
        n=len(a),
        mae=a.mean().item(),
        steer=a[:, 0].mean().item(),
        speed=a[:, 1].mean().item(),
        p99=float(np.quantile(a.numpy(), 0.99)),
        rmse=a.square().mean().sqrt().item(),
    )


def synthetic(role):
    """Random FP32 teacher and observations for testing the pipeline only."""
    fast = role == "fast"
    rng = np.random.default_rng(2027 if fast else 2028)
    widths = [58, 16, 32, 2] if fast else [40, 12, 16, 2]
    n = 1024
    obs = rng.standard_normal((n, 608 if fast else 400)).astype(np.float32)
    index = np.arange(widths[0])
    if fast:
        index[-2:] = [400, 408]
    model = dict(input_index=index, speed_log_gain=np.float32(0), speed_bias=np.float32(0))
    if fast:
        model.update(speed_top_gain=np.float32(.15), speed_top_knee=np.float32(.25),
                     speed_table=rng.uniform(0, .15, 128).astype(np.float32))
    inputs = obs[:, index]
    x = torch.from_numpy(inputs)
    for key, fan_in, fan_out in zip(KEYS, widths, widths[1:]):
        w = rng.normal(0, 1 / np.sqrt(fan_in), (fan_out, fan_in)).astype(np.float32)
        b = rng.normal(0, .03, fan_out).astype(np.float32)
        model[key + "_weight"], model[key + "_bias"] = w, b
        x = F.linear(x, torch.from_numpy(w), torch.from_numpy(b))
        x = x.tanh() if key == "out" else x.relu()
    actions = SpeedHead(model)(x, torch.from_numpy(obs)).numpy()
    data = dict(observations=obs, actions=actions, inputs=inputs,
                episode_seed=np.arange(n) // 16)
    return model, data


def run(role, dest, source=None):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    m, d = load(role, source) if source is not None else synthetic(role)
    ids = split(d)
    if any(len(v) == 0 for v in ids.values()):
        raise ValueError("Need at least one episode per split")
    obs = torch.tensor(d["observations"])
    target = torch.tensor(d["actions"])
    assert np.array_equal(d["inputs"], d["observations"][:, m["input_index"]])
    train = torch.tensor(ids["train"])
    net = Student(m, torch.tensor(d["inputs"][train]))
    orig = copy.deepcopy(net)
    print(role, [(k, len(ix)) for k, ix in ids.items()], flush=True)
    best = (float("inf"), None, None)
    history = []
    for epoch in range(101):
        if epoch == 1 or epoch == 61:
            if epoch == 61:
                net = copy.deepcopy(best[2])
                for layer in net.layers:
                    layer.w.requires_grad_(False)
            opt = torch.optim.Adam(
                [p for p in net.parameters() if p.requires_grad], lr=2e-4
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, 60 if epoch == 1 else 40, eta_min=2e-6
            )
        if epoch:
            for ix in train[torch.randperm(len(train))].split(512):
                e = net(obs[ix]) - target[ix]
                loss = (e.square() + 0.02 * e.abs()).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
                opt.step()
            sched.step()
        with torch.no_grad():
            va = ids["dev"]
            r = stats(net(obs[va]), target[va])
            history.append(dict(epoch=epoch, **r))
            score = r["rmse"] + 0.25 * r["mae"]
            if epoch and score < best[0]:
                best = (score, epoch, copy.deepcopy(net))
            if epoch % 20 == 0:
                print(role, epoch, r["mae"], r["rmse"], flush=True)
    with open(dest / (role + "_history.csv"), "w") as f:
        o = csv.DictWriter(f, fieldnames=history[0])
        o.writeheader()
        o.writerows(history)
    info = {
        "epoch": best[1],
        "data_seeds": {
            k: np.unique(d["episode_seed"][ix]).tolist() for k, ix in ids.items()
        },
    }
    torch.save(best[2].state_dict(), dest / (role + "_master.pt"))
    for label, model in [("initial", orig), ("qat", best[2])]:
        with torch.no_grad():
            a = model.pack(m)
            tag = role + "_" + label
            np.savez(dest / (tag + ".npz"), **a)
            script = torch.jit.script(IntegerActor(a).eval())
            script.save(str(dest / (tag + ".pt")))
            out = script(obs)
            err = (out - model(obs)).abs().max().item()
            assert err < 2e-5, err
            info[label] = {k: stats(out[ix], target[ix]) for k, ix in ids.items()}
            info[label]["max_delta_fake_int"] = err
            print(tag, info[label]["test"], "parity", err, flush=True)
    save_json(dest / (role + "_report.json"), info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, help="Directory with models/ and calibration/")
    p.add_argument("--out", type=Path, default=ROOT / "retrained")
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    print("Synthetic mechanism test" if args.data is None else f"Using {args.data}")
    for r in ["fast", "launch"]:
        run(r, args.out, args.data)
