import torch
import torch.nn as nn
import torch.nn.functional as F


class UncertaintyReweightedSupConLoss(nn.Module):

    def __init__(self, temperature=0.07, base_temperature=0.07):
        super(UncertaintyReweightedSupConLoss, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features, labels, sigmas):
        device = features.device
        batch_size = features.shape[0]

        sample_sigma = torch.mean(sigmas, dim=(1, 2))

        weights = torch.exp(-sample_sigma)

        weights = weights / (weights.mean() + 1e-6)

        features = F.normalize(features, dim=1)

        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T),
            self.temperature
        )

        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)

        mask_sum = mask.sum(1)
        mask_sum = torch.where(mask_sum == 0, torch.ones_like(mask_sum), mask_sum)

        per_sample_loss = - (mask * log_prob).sum(1) / mask_sum

        weighted_loss = (per_sample_loss * weights).mean()

        return weighted_loss


def minimax_kl_loss(p, q):
    p = p + 1e-6
    q = q + 1e-6

    res = p * (torch.log(p) - torch.log(q))

    return torch.mean(torch.sum(res, dim=-1), dim=1)
