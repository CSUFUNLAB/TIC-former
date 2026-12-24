import torch
import torch.nn as nn
import torch.nn.functional as F

# --- 关键修改：从你保存的 Tattn.py 中导入 ---
from .Tattn import AnomalyAttention, AttentionLayer


class EncoderLayer(nn.Module):
    """
    编码器层 (Encoder Layer)
    -----------------------
    功能：包含一个 Attention 层 (带 Dynamic Sigma) 和一个前馈网络 (Feed Forward)。
    """

    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention

        # 使用 Conv1d 作为前馈网络 (Anomaly Transformer 原版设计)
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None):
        # 1. Attention 子层
        # 调用 Tattn.py 中的 AttentionLayer -> AnomalyAttention
        # 返回值包含 sigma (来自 SigmaNet)
        new_x, attn, mask, sigma = self.attention(
            x, x, x,
            attn_mask=attn_mask
        )

        # 残差连接 + LayerNorm
        x = x + self.dropout(new_x)
        y = x = self.norm1(x)

        # 2. Feed Forward 子层
        # 调整维度以适应 Conv1d: [Batch, Time, Dim] -> [Batch, Dim, Time]
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        # 残差连接 + LayerNorm
        return self.norm2(x + y), attn, mask, sigma


class Encoder(nn.Module):
    """
    编码器堆叠 (Encoder Stack)
    -------------------------
    功能：堆叠多层 EncoderLayer，并收集每一层的中间结果 (series, prior, sigma) 用于 Loss 计算。
    """

    def __init__(self, attn_layers, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        # x: [Batch, Length, D_model]
        series_list = []
        prior_list = []
        sigma_list = []

        for attn_layer in self.attn_layers:
            x, series, prior, sigma = attn_layer(x, attn_mask=attn_mask)
            series_list.append(series)
            prior_list.append(prior)
            sigma_list.append(sigma)

        if self.norm is not None:
            x = self.norm(x)

        return x, series_list, prior_list, sigma_list


class TemporalStream(nn.Module):
    """
    TIC-Former 时域流模块 (Temporal Stream)
    --------------------------------------
    功能：捕捉时间维度上的模式（拥塞的抖动 vs 干扰的持续）。
    输入：经过 Embedding 的特征 [Batch, Win_Size, d_model]
    输出：全局时域特征向量 [Batch, d_model]
    """

    def __init__(self, win_size, d_model=512, n_heads=8, e_layers=3, d_ff=512,
                 dropout=0.0, activation='gelu', output_attention=True):
        super(TemporalStream, self).__init__()
        self.output_attention = output_attention

        # 构建 Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        # 这里调用的是你 Tattn.py 里修改过的 AnomalyAttention
                        AnomalyAttention(win_size, False, attention_dropout=dropout, output_attention=output_attention),
                        d_model, n_heads),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation
                ) for l in range(e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )

    def forward(self, x_emb):
        """
        Args:
            x_emb: 这里的输入应该是 Embedding 后的数据 [Batch, Win_Size, d_model]
                   (Embedding 层通常放在主模型 TIC_Former 中，以便双流复用或独立控制)
        """
        # 1. 经过 Encoder 提取时序特征
        # enc_out: [Batch, Win_Size, d_model]
        enc_out, series, prior, sigmas = self.encoder(x_emb)

        # 2. 池化策略 (Pooling)
        # 使用 Mean Pooling。
        # 物理意义：拥塞通常表现为高频噪声，均值池化有助于平滑这些噪声，
        # 提取出时间窗口内的"平均状态"，这对于区分拥塞和干扰至关重要。
        pool_feat = torch.mean(enc_out, dim=1)  # [Batch, d_model]

        if self.output_attention:
            # 返回 pool_feat 用于分类/对比
            # 返回 series, prior, sigmas 用于计算 Minimax Loss
            return pool_feat, enc_out, series, prior, sigmas
        else:
            return pool_feat