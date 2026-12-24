"""Compact TIC adaptation with an optional class-conditioned training branch."""
import torch
from torch import nn
from torch.nn import functional as F


class ConditionalTIC(nn.Module):
    def __init__(self, encoder, classes=7):
        super().__init__()
        self.classes = classes
        first, _, last = encoder.bg_cls_head
        # The archived network applies GRL immediately before bg_cls_head.
        # Expose its reversed feature here; the task heads are unchanged.
        encoder.bg_cls_head = nn.Identity()
        self.encoder = encoder
        self.domain_head = nn.Sequential(nn.Linear(first.in_features + classes, first.out_features),
                                         nn.ReLU(), last)

    def set_grl(self, enabled, coefficient):
        self.encoder.set_grl(enabled, coefficient)

    def forward(self, x, labels=None):
        if self.training and labels is None:
            raise ValueError("Conditional training requires source task labels")
        if not self.training and labels is not None:
            raise ValueError("No labels in inference")
        result = self.encoder(x)
        feature = result.pop("logits_bg")
        if self.training:
            onehot = F.one_hot(labels, self.classes).to(feature.dtype)
            result["logits_bg"] = self.domain_head(torch.cat([feature, onehot], 1))
        return result
