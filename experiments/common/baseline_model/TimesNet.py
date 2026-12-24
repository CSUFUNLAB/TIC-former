import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
import numpy as np


def FFT_for_Period(x, k=2):
    xf = torch.fft.rfft(x, dim=1)
    # 取频率分量的平均振幅
    frequency_list = torch.abs(xf).mean(0).mean(-1)
    frequency_list[0] = 0  # 屏蔽直流分量

    # 针对短序列的保护
    actual_k = min(k, frequency_list.size(0) - 1)
    if actual_k < 1:
        return [1], torch.ones(1).to(x.device)

    _, top_list = torch.topk(frequency_list, actual_k)
    top_list = top_list.detach().cpu().numpy()

    periods = x.shape[1] // top_list

    # 确保周期合理
    safe_periods = []
    for p in periods:
        if p >= x.shape[1]:
            safe_periods.append(x.shape[1] // 2 if x.shape[1] > 2 else 1)
        elif p < 1:
            safe_periods.append(1)
        else:
            safe_periods.append(int(p))

    # 返回周期列表和对应的权重 Tensor
    return safe_periods, frequency_list[top_list]


class Inception_Block_V1(nn.Module):
    def __init__(self, in_channels, out_channels, num_kernels=6, init_weight=True):
        super(Inception_Block_V1, self).__init__()
        self.num_kernels = num_kernels
        kernels = []
        for i in range(self.num_kernels):
            kernels.append(nn.Conv2d(in_channels, out_channels, kernel_size=2 * i + 1, padding=i))
        self.kernels = nn.ModuleList(kernels)
        if init_weight:
            self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        res_list = []
        for i in range(self.num_kernels):
            res_list.append(self.kernels[i](x))
        res = torch.stack(res_list, dim=-1).mean(-1)
        return res


class TimesBlock(nn.Module):
    def __init__(self, configs):
        super(TimesBlock, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = 0
        self.k = configs.top_k
        self.conv = nn.Sequential(
            Inception_Block_V1(configs.d_model, configs.d_ff, num_kernels=configs.num_kernels),
            nn.GELU(),
            Inception_Block_V1(configs.d_ff, configs.d_model, num_kernels=configs.num_kernels)
        )

    def forward(self, x):
        B, T, N = x.size()
        period_list, period_weight = FFT_for_Period(x, self.k)

        # Keep a [1, k] axis for the period softmax.
        if not torch.is_tensor(period_weight):
            period_weight = torch.tensor(period_weight).to(x.device)
        period_weight = period_weight.unsqueeze(0)  # 变为 [1, k]

        res = []
        for i in range(len(period_list)):
            period = period_list[i]
            if (T) % period != 0:
                length = ((T // period) + 1) * period
                padding = torch.zeros([B, length - T, N]).to(x.device)
                out = torch.cat([x, padding], dim=1)
            else:
                length = T
                out = x

            # 重塑为 2D 图像
            out = out.reshape(B, length // period, period, N).permute(0, 3, 1, 2).contiguous()
            out = self.conv(out)
            out = out.permute(0, 2, 3, 1).reshape(B, -1, N)
            res.append(out[:, :T, :])

        res = torch.stack(res, dim=-1)

        period_weight = F.softmax(period_weight, dim=1)  # [1, k]
        period_weight = period_weight.unsqueeze(1).unsqueeze(1)

        res = torch.sum(res * period_weight, -1)
        res = res + x
        return res


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len

        self.model = nn.ModuleList([TimesBlock(configs) for _ in range(configs.e_layers)])
        self.enc_embedding = nn.Linear(configs.enc_in, configs.d_model)
        self.layer_norm = nn.LayerNorm(configs.d_model)

        if self.task_name == 'classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(configs.d_model * configs.seq_len, configs.num_class)

    def classification(self, x_enc, x_mark_enc):
        enc_out = self.enc_embedding(x_enc)
        for i in range(len(self.model)):
            enc_out = self.layer_norm(self.model[i](enc_out))

        output = self.act(enc_out)
        output = self.dropout(output)
        output = output.reshape(output.shape[0], -1)
        output = self.projection(output)
        return output

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'classification':
            return self.classification(x_enc, x_mark_enc)
        return None
