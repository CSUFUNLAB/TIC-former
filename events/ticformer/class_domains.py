"""Training-only copies of a conditional discriminator, one per task class."""
from copy import deepcopy

import torch
from torch import nn


class ClassDomains(nn.Module):
    def __init__(self, head, loads):
        super().__init__()
        if len(set(loads)) not in (2, 4) or not set(loads) <= set(range(4)):
            raise ValueError("Expected two or four training loads")
        self.heads = nn.ModuleList(deepcopy(head) for _ in range(7))
        self.register_buffer("active", torch.tensor([i in loads for i in range(4)]),
                             persistent=False)

    def forward(self, h):
        if not self.training:
            raise RuntimeError("Class-specific domains are not available at inference")
        token = h[:, -7:]
        if not (((token == 0) | (token == 1)).all() and (token.sum(1) == 1).all()):
            raise ValueError("Missing class indicator")
        logits = torch.stack([head(h) for head in self.heads], 1)
        selected = (logits * token.unsqueeze(-1)).sum(1)
        return selected.masked_fill(~self.active, -torch.inf)


def pairs(y, d):
    counts = torch.bincount(y * 4 + d, minlength=28).reshape(7, 4)
    available = counts.sum(1, keepdim=True) - counts
    return torch.stack((counts.sum(1), (counts * (available > 0)).sum(1))).tolist()
