"""Global neural network (a small TiDE-style encoder/decoder MLP) trained on all items.

Input : last 56 days of sales (divided by the item's recent mean), a few summary statistics,
        an item embedding, and the known covariates of the next 28 days.
Output: 28 non-negative multipliers of the item's recent mean. Loss: Tweedie deviance or squared error.
The forecast is the average over several random seeds.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from common import H, Data

L = 56


def day_covariates(data: Data) -> np.ndarray:
    cal = data.cal
    n = len(cal)
    names = sorted(set(cal.event_name_1.dropna()) | set(cal.event_name_2.dropna()))
    types = sorted(set(cal.event_type_1.dropna()) | set(cal.event_type_2.dropna()))
    wd = np.eye(7)[cal.wday.to_numpy() - 1]
    ev = np.zeros((n, len(names)))
    ty = np.zeros((n, len(types)))
    for col_n, col_t in (("event_name_1", "event_type_1"), ("event_name_2", "event_type_2")):
        for d, (name, typ) in enumerate(zip(cal[col_n], cal[col_t])):
            if isinstance(name, str):
                ev[d, names.index(name)] = 1
                ty[d, types.index(typ)] = 1
    doy = cal.date.dt.dayofyear.to_numpy() / 365.25 * 2 * np.pi
    mday = cal.date.dt.day.to_numpy() / 31
    return np.column_stack([wd, cal.snap_TX.to_numpy(), mday, np.sin(doy), np.cos(doy), ty, ev]).astype(np.float32)


def price_covariates(data: Data) -> np.ndarray:
    import pandas as pd

    P = pd.DataFrame(data.P.T)
    a = (P / P.expanding().mean() - 1).to_numpy(np.float32).T
    b = (P / P.rolling(56, min_periods=7).mean() - 1).to_numpy(np.float32).T
    return np.nan_to_num(np.stack([a, b], axis=-1))


class Block(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        return self.norm(x + self.net(x))


class Net(nn.Module):
    def __init__(self, n_items: int, n_cov: int, n_static: int, width: int = 256, dec: int = 8):
        super().__init__()
        self.emb = nn.Embedding(n_items, 16)
        self.cov = nn.Sequential(nn.Linear(n_cov, 32), nn.ReLU(), nn.Linear(32, 4))
        self.inp = nn.Linear(L + H * 4 + 16 + n_static, width)
        self.blocks = nn.Sequential(*[Block(width, 0.1) for _ in range(3)])
        self.dec = nn.Linear(width, H * dec)
        self.temporal = nn.Sequential(nn.Linear(dec + n_cov, 64), nn.ReLU(), nn.Linear(64, 1))
        self.skip = nn.Linear(L, H)
        self.d = dec

    def forward(self, past, cov, static, item):
        c = self.cov(cov).flatten(1)
        z = self.blocks(torch.relu(self.inp(torch.cat([past, c, self.emb(item), static], dim=1))))
        d = self.dec(z).view(-1, H, self.d)
        out = self.temporal(torch.cat([d, cov], dim=2)).squeeze(-1) + self.skip(past)
        return nn.functional.softplus(out - 0.5)


class Batcher:
    def __init__(self, data: Data, T: int):
        n = data.n_items
        days = np.arange(data.Y.shape[1])
        valid = days[None, :] >= data.release[:, None]
        z = np.zeros(data.Y.shape, dtype=np.float32)
        z[:, :T] = np.where(valid[:, :T], np.nan_to_num(data.Y[:, :T]), 0)
        self.release = torch.as_tensor(data.release, dtype=torch.long)
        pad = L + 365
        self.pad = pad
        self.z = torch.as_tensor(np.concatenate([np.zeros((n, pad), np.float32), z], axis=1))
        v = np.concatenate([np.zeros((n, pad), bool), valid], axis=1).astype(np.float64)
        self.cs = torch.as_tensor(np.concatenate([np.zeros((n, 1)), np.cumsum(self.z.numpy(), axis=1, dtype=np.float64)], axis=1))
        self.cn = torch.as_tensor(np.concatenate([np.zeros((n, 1)), np.cumsum(v, axis=1)], axis=1))
        self.day = torch.as_tensor(day_covariates(data))
        self.price = torch.as_tensor(price_covariates(data))

    def mean(self, i, r, w):
        hi = r + self.pad + 1
        count = self.cn[i, hi] - self.cn[i, hi - w]
        return ((self.cs[i, hi] - self.cs[i, hi - w]) / count.clamp(min=1)).float()

    def __call__(self, i: torch.Tensor, r: torch.Tensor):
        """i: item index, r: last observed day index (0-based)."""
        scale = self.mean(i, r, 182).clamp(min=0.2)
        past_idx = r[:, None] + self.pad + torch.arange(-L + 1, 1)
        past = self.z[i[:, None], past_idx] / scale[:, None]
        same = past[:, -56:].view(len(i), 8, 7).mean(dim=1)  # weekday profile, aligned to r
        stats = torch.stack([
            self.mean(i, r, 7) / scale, self.mean(i, r, 28) / scale, self.mean(i, r, 365) / scale,
            (past[:, -28:] == 0).float().mean(dim=1), torch.log(scale),
            ((r - self.release[i]).float() / 1000.0)], dim=1)
        static = torch.cat([stats, same], dim=1)
        fut = r[:, None] + torch.arange(1, H + 1)
        cov = torch.cat([self.day[fut], self.price[i[:, None], fut]], dim=2)
        return past, cov, static, i, scale


def tweedie_loss(y, mu, p: float = 1.1):
    mu = mu.clamp(min=1e-4)
    return -y * mu.pow(1 - p) / (1 - p) + mu.pow(2 - p) / (2 - p)


def train_one(data: Data, T: int, seed: int, steps: int, batch: int = 512, train_days: int = 1095,
              loss_name: str = "tweedie") -> np.ndarray:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    bt = Batcher(data, T)
    items = np.flatnonzero(data.release < T - H - 7)
    lo = np.maximum(data.release[items] + 7, T - 1 - H - train_days)
    hi = T - 1 - H  # last origin whose 28 targets are all observed
    christmas = torch.as_tensor(((data.cal.month == 12) & (data.cal.date.dt.day == 25)).to_numpy())

    probe = bt(torch.as_tensor(items[:2]), torch.full((2,), T - 1))
    net = Net(data.n_items, probe[1].shape[2], probe[2].shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
    z_all = bt.z[:, bt.pad:]
    net.train()
    for _ in range(steps):
        k = rng.integers(0, len(items), size=batch)
        i = torch.as_tensor(items[k])
        r = torch.as_tensor(rng.integers(lo[k], hi + 1))
        past, cov, static, ii, scale = bt(i, r)
        fut = r[:, None] + torch.arange(1, H + 1)
        y = z_all[i[:, None], fut] / scale[:, None]
        mask = (~christmas[fut]).float()
        pred = net(past, cov, static, ii)
        weight = scale.sqrt()[:, None] * mask
        err = (y - pred) ** 2 if loss_name == "squared" else tweedie_loss(y, pred)
        loss = (err * weight).sum() / weight.sum()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()

    net.eval()
    out = np.zeros((data.n_items, H))
    avail = np.flatnonzero(data.release < T)
    with torch.no_grad():
        i = torch.as_tensor(avail)
        past, cov, static, ii, scale = bt(i, torch.full((len(avail),), T - 1))
        out[avail] = (net(past, cov, static, ii) * scale[:, None]).numpy()
    return out


def run_nn(data: Data, T: int, seeds: tuple[int, ...] = (0, 1, 2), steps: int = 3000,
           loss_name: str = "tweedie") -> dict[str, np.ndarray]:
    return {"NeuralNet": np.mean([train_one(data, T, s, steps, loss_name=loss_name) for s in seeds], axis=0)}
