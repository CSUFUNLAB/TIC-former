import torch
import torch.nn as nn
import torch.nn.functional as F

class StrengthenedSupConLoss(nn.Module):
    def __init__(self, temperature=0.07, ignore_index=-1, beta=2.0):
        super(StrengthenedSupConLoss, self).__init__()
        self.temperature = temperature
        self.ignore_index = ignore_index
        self.beta = beta  # 初始强化系数

    def forward(self, features, y, bg):
        device = features.device
        y = y.view(-1, 1)
        bg = bg.view(-1, 1)

        # 过滤
        valid_mask = (bg != self.ignore_index).view(-1)
        if valid_mask.sum() < 2:
            return torch.tensor(0.0, device=device, requires_grad=True)

        f = F.normalize(features[valid_mask], p=2, dim=1)
        yv, bgv = y[valid_mask], bg[valid_mask]
        B = f.size(0)

        # 相似度计算
        logits = torch.div(torch.matmul(f, f.T), self.temperature)
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()

        # 掩码构造
        logits_mask = torch.ones((B, B), device=device).fill_diagonal_(0)
        same_y = torch.eq(yv, yv.T).float()
        diff_bg = torch.ne(bgv, bgv.T).float()

        # 【核心强化逻辑】
        # 对跨域正样本 (same y, different bg) 乘以 self.beta
        weight_matrix = torch.ones((B, B), device=device) + (self.beta - 1.0) * diff_bg
        pos_mask = (same_y * logits_mask) * weight_matrix

        # 计算 Log-Softmax
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)

        # 损失聚合
        pos_cnt = pos_mask.sum(1)
        valid_idx = pos_cnt > 0
        if valid_idx.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        loss = -(pos_mask * log_prob).sum(1)[valid_idx] / pos_cnt[valid_idx]
        return loss.mean()