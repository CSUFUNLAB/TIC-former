"""TIC-Former reference reconstruction. Formula numbers refer to the accepted paper."""

import math

import torch
from torch import nn
from torch.nn import functional as F

EPS = 1e-6


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, strength):
        ctx.strength = strength
        return z.view_as(z)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.strength * grad, None


def supervised_contrast(z, y, domain, temperature):
    same = y[:, None] == y[None, :]
    pos = same & (domain[:, None] != domain[None, :])
    active = pos.any(1)
    if not active.any():
        return z.sum() * 0
    u = F.normalize(z, dim=1)
    logits = (u @ u.T / temperature)[active]
    # Same-class same-domain pairs, including self, are neither positives nor negatives.
    logp = logits.masked_fill((same & ~pos)[active], -torch.inf).log_softmax(1)
    chosen = pos[active]
    return -(logp.masked_fill(~chosen, 0).sum(1) / chosen.sum(1)).mean()


def direction_mask(size):
    # (20) row=query, column=key, ordered from lower to higher layers.
    return torch.full((size, size), -torch.inf).triu(1)


class QKV(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.proj = nn.Linear(width, 3 * width)

    def forward(self, x):
        n, t, w = x.shape
        q, k, v = self.proj(x).view(n, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        return q @ k.transpose(-2, -1) / math.sqrt(k.size(-1)), v

    @staticmethod
    def join(x):
        return x.transpose(1, 2).flatten(2)


class MCDA(nn.Module):
    def __init__(self, width, heads, beta):
        super().__init__()
        self.moment = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, width))
        self.scale = nn.Linear(width * 2, 1)
        self.attention = QKV(width, heads)
        self.beta = beta

    def forward(self, e):
        mu = e.mean(1, keepdim=True)
        std = ((e - mu).square().mean(1, keepdim=True) + EPS).sqrt()  # (9)
        s = self.moment(torch.cat((mu, std), -1))  # (10)
        sigma = F.softplus(self.scale(torch.cat((s.expand_as(e), e), -1))) + EPS  # (11)
        t = torch.arange(e.size(1), device=e.device)
        kernel = torch.exp(-0.5 * ((t[:, None] - t[None, :]) / sigma).square())  # (12)
        p = (kernel / (kernel.sum(-1, keepdim=True) + EPS)).unsqueeze(1)  # (13)
        score, v = self.attention(e)  # (14)
        a = (score + self.beta * (p + EPS).log()).softmax(-1)  # (15)
        time = QKV.join(a @ v)  # (16)
        series = score.softmax(-1)
        # (25) sum over keys and time; mean over heads and samples.
        kl = ((p - series) * (p.clamp_min(1e-30).log() - score.log_softmax(-1))).sum((-1, -2))
        return time, kl.mean()


class DualBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        w, h = cfg["width"], cfg["heads"]
        self.mcda = MCDA(w, h, cfg["beta"])
        self.variable = QKV(w, h)
        self.mlp = nn.Sequential(
            nn.Linear(w, cfg["ff"]), nn.GELU(), nn.Dropout(cfg["dropout"]), nn.Linear(cfg["ff"], w)
        )
        self.norm_t, self.norm_v = nn.LayerNorm(w), nn.LayerNorm(w)
        self.dropout = nn.Dropout(cfg["dropout"])

    def forward(self, time, var, mask):
        t, assoc = self.mcda(time)
        scores, v = self.variable(var)  # (18)
        weights = (scores + mask).softmax(-1)  # (19)
        transformed = self.mlp(QKV.join(weights @ v))  # (21)
        return (
            self.norm_t(time + self.dropout(t)),
            self.norm_v(var + self.dropout(transformed)),
            assoc,
        )


class TIC_Former(nn.Module):
    def __init__(self, cfg, order, domains):
        super().__init__()
        self.cfg = cfg
        w = cfg["width"]
        self.register_buffer("order", torch.tensor(order))
        self.register_buffer("mask", direction_mask(len(order)))
        self.time = nn.Linear(len(order), w)
        self.var = nn.Linear(10, w)
        self.blocks = nn.ModuleList(DualBlock(cfg) for _ in range(cfg["layers"]))
        self.gate = nn.Linear(2 * w, w)
        self.alarm = nn.Linear(w, 2)
        self.type_head = nn.Linear(w, 6)
        self.domains = domains
        if domains:
            self.discriminators = nn.ModuleList(
                nn.Sequential(nn.Linear(w + c, w), nn.GELU(), nn.Linear(w, len(domains)))
                for c in (2, 6)
            )

    def forward(self, x):
        t = self.time(x)
        v = self.var(x.index_select(2, self.order).transpose(1, 2))
        assoc = []
        for block in self.blocks:
            t, v, loss = block(t, v, self.mask)
            assoc.append(loss)
        t, v = t.mean(1), v.mean(1)  # (17), (22)
        g = self.gate(torch.cat((t, v), 1)).sigmoid()  # (23)
        z = g * t + (1 - g) * v  # (24)
        return self.alarm(z), self.type_head(z), z, torch.stack(assoc).mean()

    def objective(self, x, y, d):
        alarm, types, z, assoc = self(x)
        jam = y > 0
        tasks = [(alarm, jam.long(), z, d)]
        if self.domains and jam.any():
            tasks.append((types[jam], y[jam] - 1, z[jam], d[jam]))
        loss = self.cfg["aux"] * assoc
        for i, (logits, target, rep, domain) in enumerate(tasks):
            loss = loss + F.cross_entropy(logits, target)
            if self.domains:
                code = F.one_hot(target, logits.size(1)).to(rep.dtype)
                rev = GRL.apply(rep, self.cfg["grl"])
                pred = self.discriminators[i](torch.cat((rev, code), 1))  # (26)
                loss = loss + self.cfg["bg"] * F.cross_entropy(pred, domain)
                loss = loss + self.cfg["con"] * supervised_contrast(
                    rep, target, domain, self.cfg["temperature"]
                )
        return loss  # (27)
