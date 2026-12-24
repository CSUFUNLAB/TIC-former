import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from math import sqrt


class MomentExtractor(nn.Module):
    def __init__(self, window_size=5):
        super(MomentExtractor, self).__init__()
        self.window_size = window_size
        self.pad = window_size // 2

    def forward(self, x):
        x = x.transpose(1, 2)

        x_padded = F.pad(x, (self.pad, self.pad), mode='replicate')

        local_mean = F.avg_pool1d(x_padded, kernel_size=self.window_size, stride=1, padding=0)

        local_sq_mean = F.avg_pool1d(x_padded ** 2, kernel_size=self.window_size, stride=1, padding=0)
        local_var = local_sq_mean - local_mean ** 2
        local_std = torch.sqrt(torch.clamp(local_var, min=1e-6))

        if local_mean.shape[2] > x.shape[2]:
            local_mean = local_mean[:, :, :x.shape[2]]
            local_std = local_std[:, :, :x.shape[2]]

        return local_mean.transpose(1, 2), local_std.transpose(1, 2)


class DynamicSigmaNet(nn.Module):
    def __init__(self, d_model, n_heads, window_size=5):
        super(DynamicSigmaNet, self).__init__()
        self.moment_extractor = MomentExtractor(window_size=window_size)

        self.mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, n_heads),
            nn.Softplus()
        )
        nn.init.constant_(self.mlp[2].bias, 1.0)
    def forward(self, x):

        mean, std = self.moment_extractor(x)

        stats = torch.cat([mean, std], dim=-1)

        sigma = self.mlp(stats) + 1e-5

        return sigma


class TriangularCausalMask():
    def __init__(self, B, L, device="cpu"):
        mask_shape = [B, 1, L, L]
        with torch.no_grad():
            self._mask = torch.triu(torch.ones(mask_shape, dtype=torch.bool), diagonal=1).to(device)

    @property
    def mask(self):
        return self._mask


class AnomalyAttention(nn.Module):
    def __init__(self, win_size, mask_flag=True, scale=None, attention_dropout=0.0, output_attention=False):
        super(AnomalyAttention, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)


    def forward(self, queries, keys, values, sigma, attn_mask):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, device=queries.device)
            scores.masked_fill_(attn_mask.mask, -np.inf)

        attn = scale * scores
        series_attn = self.dropout(torch.softmax(attn, dim=-1))

        sigma = sigma.permute(0, 2, 1).unsqueeze(-1)

        x_idx = torch.arange(L).unsqueeze(0).to(queries.device)
        y_idx = torch.arange(L).unsqueeze(1).to(queries.device)
        distances = torch.abs(x_idx - y_idx).unsqueeze(0).unsqueeze(0)

        gaussian_kernel = torch.exp(- (distances ** 2) / (2 * (sigma ** 2)))

        prior_attn = gaussian_kernel / (gaussian_kernel.sum(dim=-1, keepdim=True) + 1e-6)

        V = torch.einsum("bhls,bshd->blhd", series_attn, values)

        if self.output_attention:
            return (V.contiguous(), series_attn, prior_attn, sigma)
        else:
            return (V.contiguous(), None)


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None,
                 d_values=None):
        super(AttentionLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.inner_attention = attention

        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)

        self.sigma_net = DynamicSigmaNet(d_model, n_heads)

        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        x = queries

        queries_proj = self.query_projection(queries).view(B, L, H, -1)
        keys_proj = self.key_projection(keys).view(B, S, H, -1)
        values_proj = self.value_projection(values).view(B, S, H, -1)

        sigma = self.sigma_net(x)

        out, series, prior, sigma = self.inner_attention(
            queries_proj,
            keys_proj,
            values_proj,
            sigma,
            attn_mask
        )

        out = out.view(B, L, -1)
        return self.out_projection(out), series, prior, sigma
