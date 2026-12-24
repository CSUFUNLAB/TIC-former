import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from math import sqrt


# ============================================================
# 核心创新模块 1: 统计矩提取器 (Moment Extractor)
# 作用: 计算局部时间窗口内的均值和方差，捕捉拥塞的"突发性"特征
# ============================================================
class MomentExtractor(nn.Module):
    def __init__(self, window_size=5):
        super(MomentExtractor, self).__init__()
        self.window_size = window_size
        self.pad = window_size // 2

    def forward(self, x):
        # Input: [Batch, Length, D_model]
        # Transpose for AvgPool1d: [Batch, D_model, Length]
        x = x.transpose(1, 2)

        # === 核心修改: 手动复制填充 ===
        # F.avg_pool1d 默认只能补0，所以我们必须先手动 pad
        # pad格式: (左边补几位, 右边补几位)
        # mode='replicate': 复制边缘值 (例如 [10, ...] -> [10, 10, ...])
        # 这样边缘的方差会保持为 0，而不是因为补了 0 而变成巨大方差
        x_padded = F.pad(x, (self.pad, self.pad), mode='replicate')

        # 1. 计算局部均值 (Mean)
        # 使用 AvgPool1d 实现滑动窗口平均
        local_mean = F.avg_pool1d(x_padded, kernel_size=self.window_size, stride=1, padding=0)

        # 2. 计算局部标准差 (Std)
        # Var(X) = E[X^2] - (E[X])^2
        local_sq_mean = F.avg_pool1d(x_padded ** 2, kernel_size=self.window_size, stride=1, padding=0)
        local_var = local_sq_mean - local_mean ** 2
        local_std = torch.sqrt(torch.clamp(local_var, min=1e-6))  # 极小值防NaN

        # 处理 Padding 导致的边缘尺寸可能不匹配问题 (截断到原始长度)
        if local_mean.shape[2] > x.shape[2]:
            local_mean = local_mean[:, :, :x.shape[2]]
            local_std = local_std[:, :, :x.shape[2]]

        # 还原维度: [Batch, Length, D_model]
        return local_mean.transpose(1, 2), local_std.transpose(1, 2)


# ============================================================
# 核心创新模块 2: 动态 Sigma 网络 (Dynamic Sigma Net)
# 作用: 根据统计特征，输出自适应的高斯核宽度 sigma
# ============================================================
class DynamicSigmaNet(nn.Module):
    def __init__(self, d_model, n_heads, window_size=5):
        super(DynamicSigmaNet, self).__init__()
        self.moment_extractor = MomentExtractor(window_size=window_size)

        # 输入维度是 2 * d_model (均值+方差)
        # 这是一个轻量级的 MLP
        self.mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.Tanh(),  # Tanh 适合归一化后的数据分布
            nn.Linear(d_model // 2, n_heads),  # 为每个 Head 生成独立的 Sigma
            nn.Softplus()  # 【关键】保证 Sigma 恒为正数
        )
        nn.init.constant_(self.mlp[2].bias, 1.0)
    def forward(self, x):
        # x: [Batch, Length, D_model]

        # 1. 提取统计特征
        mean, std = self.moment_extractor(x)

        # 2. 拼接特征
        stats = torch.cat([mean, std], dim=-1)

        # 3. 生成 Sigma
        # 加上 1e-5 基础值，防止 Sigma 过于接近 0 导致除法爆炸
        sigma = self.mlp(stats) + 1e-5

        return sigma


# ============================================================
# 辅助类: 因果掩码
# ============================================================
class TriangularCausalMask():
    def __init__(self, B, L, device="cpu"):
        mask_shape = [B, 1, L, L]
        with torch.no_grad():
            self._mask = torch.triu(torch.ones(mask_shape, dtype=torch.bool), diagonal=1).to(device)

    @property
    def mask(self):
        return self._mask


# ============================================================
# 修改后的 Attention 核心逻辑
# ============================================================
class AnomalyAttention(nn.Module):
    def __init__(self, win_size, mask_flag=True, scale=None, attention_dropout=0.0, output_attention=False):
        super(AnomalyAttention, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

        # 注意：我们不再在这里初始化静态 Sigma，也不预计算 distances
        # 一切为了适应动态长度和动态 Sigma

    def forward(self, queries, keys, values, sigma, attn_mask):
        """
        sigma: 来自 SigmaNet 的动态 Sigma [Batch, Length, n_heads]
        """
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)

        # --- 1. Series Association (计算全局关联 - 标准 Attention) ---
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, device=queries.device)
            scores.masked_fill_(attn_mask.mask, -np.inf)

        attn = scale * scores
        series_attn = self.dropout(torch.softmax(attn, dim=-1))  # [B, Head, L, L]

        # --- 2. Prior Association (计算动态高斯核) ---
        # sigma: [B, L, H] -> [B, H, L, 1] 以便广播到 [B, H, L, L]
        sigma = sigma.permute(0, 2, 1).unsqueeze(-1)

        # 动态生成距离矩阵 |i-j|
        # 这一步在 forward 里做，确保兼容不同的 L
        x_idx = torch.arange(L).unsqueeze(0).to(queries.device)
        y_idx = torch.arange(L).unsqueeze(1).to(queries.device)
        distances = torch.abs(x_idx - y_idx).unsqueeze(0).unsqueeze(0)  # [1, 1, L, L]

        # 高斯公式: G(d) = exp(-d^2 / 2*sigma^2)
        # 注意：这里省略了常数项 1/(sqrt(2pi)*sigma)，因为下一步要做归一化，常数会被约掉
        gaussian_kernel = torch.exp(- (distances ** 2) / (2 * (sigma ** 2)))

        # 归一化，使其成为概率分布 (Prior Attention Map)
        prior_attn = gaussian_kernel / (gaussian_kernel.sum(dim=-1, keepdim=True) + 1e-6)

        # --- 3. 输出计算 ---
        # 使用 Series Attention 来聚合 Value (这是 Transformer 的主要特征提取路径)
        V = torch.einsum("bhls,bshd->blhd", series_attn, values)

        if self.output_attention:
            # 返回所有中间结果供 Loss 计算和可视化
            return (V.contiguous(), series_attn, prior_attn, sigma)
        else:
            return (V.contiguous(), None)


# ============================================================
# 封装层: 负责投影和调用 SigmaNet
# ============================================================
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

        # ---【改动点】替换原版 Linear 投影，使用 DynamicSigmaNet ---
        # 原版: self.sigma_projection = nn.Linear(d_model, n_heads)
        self.sigma_net = DynamicSigmaNet(d_model, n_heads)
        # -----------------------------------------------------

        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        # 保存原始输入 x，喂给 SigmaNet 计算统计特征
        x = queries

        # 1. 投影 Q, K, V
        queries_proj = self.query_projection(queries).view(B, L, H, -1)
        keys_proj = self.key_projection(keys).view(B, S, H, -1)
        values_proj = self.value_projection(values).view(B, S, H, -1)

        # 2. 计算动态 Sigma
        # [B, L, H]
        sigma = self.sigma_net(x)

        # 3. 进入核心 Attention 计算
        out, series, prior, sigma = self.inner_attention(
            queries_proj,
            keys_proj,
            values_proj,
            sigma,
            attn_mask
        )

        out = out.view(B, L, -1)
        return self.out_projection(out), series, prior, sigma