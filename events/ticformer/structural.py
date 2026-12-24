"""Compact KPI-only reconstruction of the Table VII component interventions."""
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = {
    "full": "Full TIC-Former",
    "no_time": "w/o MCDA temporal stream",
    "no_moments": "w/o moment context",
    "fixed_prior": "Fixed Gaussian prior",
    "no_assoc": "w/o prior-series association loss",
    "no_variables": "w/o cross-layer variable stream",
    "no_mask": "w/o direction-constrained mask",
    "agnostic": "Layer-agnostic KPI modeling",
    "concat": "w/o gated fusion",
    "no_domain": "w/o class-conditional domain discriminator",
    "unconditional": "Unconditional domain discriminator",
    "no_contrast": "w/o cross-load contrastive regularization",
    "no_stability": "w/o decision-stabilization losses",
}


class Temporal(nn.Module):
    def __init__(self, channels, width, variant):
        super().__init__()
        self.token = nn.Linear(channels, width)
        self.position = nn.Parameter(torch.randn(1, 10, width) * .02)
        self.qkv = nn.Linear(width, 3 * width)
        self.context = variant != "no_moments"
        self.scale = None if variant == "fixed_prior" else nn.Linear(
            width * (3 if self.context else 1), 1)
        t = torch.arange(10, dtype=torch.float32)
        self.register_buffer("distance2", (t[:, None] - t).square())
        self.out = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.LayerNorm(width))

    def forward(self, x):
        e = self.token(x) + self.position
        if self.scale is None:
            sigma = torch.ones_like(e[..., :1])
        else:
            features = e
            if self.context:
                std, avg = torch.std_mean(e, dim=1, keepdim=True, unbiased=False)
                features = torch.cat((avg.expand_as(e), std.expand_as(e), e), -1)
            sigma = F.softplus(self.scale(features)) + 1e-5
        prior = (-.5 * self.distance2 / sigma.square()).softmax(-1)
        q, k, v = self.qkv(e).chunk(3, -1)
        logits = q @ k.transpose(1, 2) / sqrt(q.size(-1))
        series = logits.softmax(-1)
        weights = (logits + (prior + 1e-6).log()).softmax(-1)
        return self.out(weights @ v).mean(1), prior, series


class Variables(nn.Module):
    def __init__(self, groups, width, variant):
        super().__init__()
        self.token = nn.Linear(10, width)
        indices = torch.arange(len(groups)).repeat_interleave(torch.tensor(groups))
        self.register_buffer("group", indices)
        self.layer = None if variant == "agnostic" else nn.Embedding(len(groups), width)
        mask = None
        if variant not in ("no_mask", "agnostic"):
            mask = torch.ones(sum(groups), sum(groups), dtype=torch.bool).triu(1)
        self.register_buffer("mask", mask)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.LayerNorm(width))

    def forward(self, x):
        tokens = self.token(x.transpose(1, 2))
        if self.layer is not None:
            tokens = tokens + self.layer(self.group)
        z, _ = self.attention(tokens, tokens, tokens, attn_mask=self.mask, need_weights=False)
        return self.mlp(z).mean(1)


def stage_contrast(f, labels, domains):
    same = labels[:, None] == labels
    positive = same & (domains[:, None] != domains)
    valid = positive.any(1)
    if not valid.any():
        return None
    # Same-class, same-load pairs are neither cross-load positives nor negatives.
    scores = f[valid] @ f.T / .07
    scores = scores.masked_fill((same & ~positive)[valid], -torch.inf)
    pos = positive[valid]
    return -(scores.log_softmax(1).masked_fill(~pos, 0).sum(1) / pos.sum(1)).mean()


def cross_load_only(features,labels,domains):
    if (features.ndim!=2 or labels.shape!=(len(features),) or domains.shape!=labels.shape
            or (domains<0).any() or (labels<0).any()):
        raise ValueError("Expected a source label and load for each projected vector")
    loss = stage_contrast(F.normalize(features,dim=1),labels,domains)
    return loss if loss is not None else features.sum()*0


class StructuralTIC(nn.Module):
    def __init__(self, variant, groups, width=32, stage_aware=False, classes=8, strict_pairs=False,
                 association_reduction="mean"):
        super().__init__()
        if association_reduction not in ("mean", "sum"):
            raise ValueError("Expected mean or sum over temporal queries")
        self.association_reduction = association_reduction
        if classes not in (2, 6, 8) or (stage_aware and classes != 8):
            raise ValueError("Use 2/6 for separate stages or 8 for the joint network")
        self.conditions = classes if classes != 8 else (8 if stage_aware else 7)
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.stage_aware = stage_aware
        self.strict_pairs = strict_pairs
        self.temporal = None if variant == "no_time" else Temporal(sum(groups), width, variant)
        self.variables = None if variant == "no_variables" else Variables(groups, width, variant)
        self.gate = nn.Linear(width * 2, width) if variant not in (
            "concat", "no_time", "no_variables") else None
        size = 2 * width if variant == "concat" else width
        self.head = nn.Linear(size, classes)
        self.project = None if variant in ("no_stability", "no_contrast") else nn.Linear(size, 128)
        self.domain = None if variant in ("no_stability", "no_domain") else nn.Linear(
            size + (0 if variant == "unconditional" else self.conditions), 4)

    def forward(self, x):
        out = {}
        if self.temporal is not None:
            t, out["prior"], out["series"] = self.temporal(x)
        if self.variables is not None:
            v = self.variables(x)
        if self.temporal is None:
            z = v
        elif self.variables is None:
            z = t
        else:
            z = torch.cat((t, v), -1)
            if self.gate is not None:
                gate = self.gate(z).sigmoid()
                z = gate * t + (1 - gate) * v
        out.update(logits=self.head(z), features=z)
        return out

    def stage_terms(self, z, y, domains, reversal):
        jam = y > 0
        # Disjoint one-hot slots: alarm 0/1, type 2..7. Only use labels in loss.
        tasks = [(jam.long(), domains, z, 0)]
        if jam.any():
            tasks.append((y[jam]-1, domains[jam], z[jam], 2))
        domain_losses, contrast_losses = [], []
        for target, d, features, offset in tasks:
            if self.domain is not None:
                h = features.detach() - reversal * (features - features.detach())
                if self.variant != "unconditional":
                    h = torch.cat((h, F.one_hot(target+offset, 8).to(h.dtype)), -1)
                domain_losses.append(F.cross_entropy(self.domain(h), d))
            if self.project is not None:
                loss = stage_contrast(F.normalize(self.project(features), dim=1), target, d)
                if loss is not None:
                    contrast_losses.append(loss)
        terms = {}
        if domain_losses:
            terms["domain"] = torch.stack(domain_losses).mean()
        if self.project is not None:
            terms["contrast"] = torch.stack(contrast_losses).mean() if contrast_losses else z.sum()*0
        return terms

    def terms(self, out, y, domains, reversal=.1):
        z = out["features"]
        losses = {}
        if self.temporal is not None and self.variant != "no_assoc":
            p, q = out["prior"], out["series"]
            kl = ((p - q) * ((p + 1e-6).log() - (q + 1e-6).log())).sum(-1)
            # The manuscript sums over time, not over batches or heads.
            losses["association"] = kl.sum(-1).mean() if self.association_reduction == "sum" else kl.mean()
        if self.stage_aware:
            losses.update(self.stage_terms(z, y, domains, reversal))
            return losses
        if self.domain is not None:
            # Identity on the forward pass; reverse only the encoder gradient.
            h = z.detach() - reversal * (z - z.detach())
            if self.variant != "unconditional":
                h = torch.cat((h, F.one_hot(y, self.conditions).to(h.dtype)), -1)
            losses["domain"] = F.cross_entropy(self.domain(h), domains)
        if self.project is not None:
            if self.strict_pairs:
                losses["contrast"] = cross_load_only(self.project(z),y,domains)
                return losses
            f = F.normalize(self.project(z), dim=1)
            if self.conditions in (2, 6):
                loss = stage_contrast(f, y, domains)
                losses["contrast"] = loss if loss is not None else f.sum() * 0
                return losses
            positive = (y[:, None] == y) & (domains[:, None] != domains)
            valid = positive.any(1)
            if valid.any():
                sim = (f @ f.T / .07).fill_diagonal_(-torch.inf)
                logp = sim[valid].log_softmax(1)
                pos = positive[valid]
                losses["contrast"] = -(logp.masked_fill(~pos, 0).sum(1) / pos.sum(1)).mean()
            else:
                losses["contrast"] = f.sum() * 0
        return losses

    def objective(self, out, ce, domains, y, epoch):
        terms = self.terms(out, y, domains, .1 * min((epoch + 1) / 10, 1))
        return (ce.mean() + .05 * terms.get("contrast", 0) + .2 * terms.get("association", 0)
                + terms.get("domain", 0))
