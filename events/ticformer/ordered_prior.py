"""Temporal prior for the ordered, two-patch TIC encoder."""
import torch
from torch import nn


class PriorAttention(nn.Module):
    def __init__(self, old):
        super().__init__()
        if old.mask_flag or old.scale is not None or not old.output_attention:
            raise ValueError("Expected unmasked temporal self-attention")
        self.dropout = old.dropout
        t = torch.arange(10, dtype=torch.float32)
        self.register_buffer("distance2", (t[:, None]-t).square(), persistent=False)

    def forward(self, queries, keys, values, sigma, attn_mask):
        if attn_mask is not None or queries.shape[1]!=10 or queries.shape[:3]!=sigma.shape:
            raise ValueError("Expected ten complete steps and per-head scale")
        score = torch.einsum("blhe,bshe->bhls", queries, keys) / queries.shape[-1]**.5
        scale = sigma.transpose(1, 2).unsqueeze(-1)
        prior = (-.5*self.distance2/scale.square()).softmax(-1)
        series = score.softmax(-1)
        fused = (score + (prior + 1e-6).log()).softmax(-1)
        msg = torch.einsum("bhls,bshd->blhd", self.dropout(fused), values)
        return msg.contiguous(), series, prior, scale


def association(res):
    # Average across queries, i.e. coefficient 0.01 on the sum for T=10.
    terms = [((p-s)*((p+1e-6).log()-(s+1e-6).log())).sum(-1).mean()
             for p,s in zip(res["prior"],res["series"])]
    return torch.stack(terms).mean()


def attach(net):
    for layer in net.encoder.temporal_stream.encoder.attn_layers:
        attn = layer.attention
        attn.inner_attention = PriorAttention(attn.inner_attention)
    return net
