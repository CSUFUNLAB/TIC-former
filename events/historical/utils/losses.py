import torch
import torch.nn as nn
import torch.nn.functional as F


class UncertaintyReweightedSupConLoss(nn.Module):
    """
    创新点核心：不确定性加权的流量无关对比损失
    (Uncertainty-Reweighted Traffic-Invariant Contrastive Loss)

    逻辑：
    1. 利用 Dynamic Sigma 作为样本"不确定性/噪声水平"的代理。
    2. Sigma 大 -> 拥塞/噪声大 -> 样本质量低 -> 降低 Loss 权重。
    3. Sigma 小 -> 信号稳定/干扰 -> 样本质量高 -> 增加 Loss 权重。
    """

    def __init__(self, temperature=0.07, base_temperature=0.07):
        super(UncertaintyReweightedSupConLoss, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features, labels, sigmas):
        """
        Args:
            features: [Batch_Size, Dim] (来自 Projection Head 的输出)
            labels:   [Batch_Size]      (0/1 标签)
            sigmas:   [Batch_Size, Win_Size, n_heads] (来自 Temporal Stream 的动态 Sigma)
        """
        device = features.device
        batch_size = features.shape[0]

        # ---------------------------------------------------------
        # 1. 计算样本权重 (Uncertainty Reweighting)
        # ---------------------------------------------------------
        # 将 (Time, Heads) 维度平均，得到每个样本的平均 Sigma 值
        # sample_sigma: [Batch_Size]
        sample_sigma = torch.mean(sigmas, dim=(1, 2))

        # 核心映射逻辑：Sigma 越大，权重越小
        # 使用指数衰减，或者 1 / (1 + sigma)
        # 这里使用 exp(-sigma) 比较平滑
        weights = torch.exp(-sample_sigma)

        # 归一化权重，使其均值为 1，保证总 Loss 规模不发生剧烈变化
        weights = weights / (weights.mean() + 1e-6)

        # ---------------------------------------------------------
        # 2. 标准 SupCon 矩阵计算
        # ---------------------------------------------------------
        # L2 归一化特征
        features = F.normalize(features, dim=1)

        # 计算相似度矩阵 (Cosine Similarity)
        # anchor_dot_contrast: [Batch, Batch]
        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T),
            self.temperature
        )

        # 数值稳定性处理 (减去最大值防止 exp 爆炸)
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # 构建 Mask
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)  # 同类为1

        # 移除对角线 (自己与自己的对比不计算在内)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # ---------------------------------------------------------
        # 3. 计算 Log Probability
        # ---------------------------------------------------------
        # 分母：所有样本的 exp 求和 (包含正样本和负样本，但不含自己)
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)

        # 分子：仅保留正样本 (mask=1) 的 log_prob
        # 计算每个样本的平均 Log-Likelihood
        # sum(mask) 可能为 0 (如果没有正样本对)，需要加 epsilon
        mask_sum = mask.sum(1)
        mask_sum = torch.where(mask_sum == 0, torch.ones_like(mask_sum), mask_sum)

        # per_sample_loss: [Batch_Size]
        # InfoNCE 公式: -1/|P| * Sum(log(...))
        per_sample_loss = - (mask * log_prob).sum(1) / mask_sum

        # ---------------------------------------------------------
        # 4. 应用权重并输出
        # ---------------------------------------------------------
        # 质量高的样本贡献更多 Loss，质量差的贡献少
        weighted_loss = (per_sample_loss * weights).mean()

        return weighted_loss


def minimax_kl_loss(p, q):
    """
    辅助损失：用于 Anomaly Transformer 的 Minimax 策略
    p (Series): [Batch, Head, Win, Win]
    q (Prior):  [Batch, Head, Win, Win]

    计算 KL(P || Q) 和 KL(Q || P)
    """
    # 加上极小值防止 log(0)
    p = p + 1e-6
    q = q + 1e-6

    # KL(P || Q) = sum(p * log(p/q))
    res = p * (torch.log(p) - torch.log(q))

    # 对最后两个维度 (Attention Map) 求和，然后对 Batch 和 Head 求平均
    return torch.mean(torch.sum(res, dim=-1), dim=1)