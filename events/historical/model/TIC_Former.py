import torch
import torch.nn as nn
from model.embed import DataEmbedding
from model.TemporalTransformer import TemporalStream
from model.Metric_patch import MetricStream
from utils.grl import GRL


class TIC_Former(nn.Module):
    def __init__(self,
                 win_size,
                 enc_in,
                 c_out=7,
                 num_bg_classes=4,
                 d_model=512,
                 n_heads=8,
                 e_layers=3,
                 d_ff=512,
                 dropout=0.0,
                 activation='gelu',
                 output_attention=True,
                 patch_len=16,
                 stride=8,
                 phy_len=8,
                 mac_len=10,
                 app_len=5,
                 # ===== 消融实验新增参数 =====
                 use_var_domain: bool = True,  # 实验 1 & 2 的开关
                 use_csa: bool = True,  # 实验 2 的开关
                 use_gated_fusion: bool = False,
                 lambda_gate: float = 0.0,
                 ):
        super(TIC_Former, self).__init__()
        self.output_attention = output_attention
        self.d_model = d_model

        # 保存消融状态
        self.use_var_domain = use_var_domain
        self.use_csa = use_csa
        self.use_gated_fusion = bool(use_gated_fusion)
        self.lambda_gate = float(lambda_gate)

        # 0. 动态索引分配
        curr_idx = 0
        self.phy_indices = list(range(curr_idx, curr_idx + phy_len))
        curr_idx += phy_len
        self.mac_indices = list(range(curr_idx, curr_idx + mac_len))
        curr_idx += mac_len
        self.app_indices = list(range(curr_idx, curr_idx + app_len))

        # 1. 编码器支柱
        self.embedding = DataEmbedding(enc_in, d_model, dropout)

        self.temporal_stream = TemporalStream(
            win_size=win_size, d_model=d_model, n_heads=n_heads,
            e_layers=e_layers, d_ff=d_ff, dropout=dropout,
            activation=activation, output_attention=output_attention
        )

        # 仅在开启变量域时初始化 MetricStream
        if self.use_var_domain:
            self.metric_stream = MetricStream(
                win_size=win_size, enc_in=enc_in, d_model=d_model,
                n_heads=n_heads, dropout=dropout,
                phy_indices=self.phy_indices, mac_indices=self.mac_indices, app_indices=self.app_indices,
                patch_len=patch_len, stride=stride
            )

        # 2. 对抗训练组件
        self.use_grl = False
        self.grl = GRL(lambd=1.0)

        # 3. 特征融合层
        # 根据你之前的逻辑，combined 维度是 d_model * 4
        self.fusion_dim = d_model * 4
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.fusion_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 4. 门控融合组件
        if self.use_gated_fusion:
            self.temp_proj = nn.Linear(d_model, d_model)
            # metric_feat = [feat_phy, feat_mac, feat_app] => 3 * d_model
            self.metric_proj = nn.Linear(d_model * 3, d_model)
            self.gate_net = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.Sigmoid()
            )

        # 5. 中期交互层 (CSA)
        if self.use_csa:
            self.csa_layer = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=n_heads,
                dropout=dropout,
                batch_first=True
            )
            self.post_csa_norm = nn.LayerNorm(d_model)

        # 6. 多任务输出头
        self.cls_head = nn.Linear(d_model, c_out)
        self.proj_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Linear(d_model, 128)
        )
        self.bg_cls_head = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.ReLU(),
            nn.Linear(d_model // 4, num_bg_classes)
        )

    def set_grl(self, enabled: bool, lambd: float = 1.0):
        self.use_grl = bool(enabled)
        self.grl.lambd = float(lambd)

    def set_gate_regularizer(self, lambda_gate: float):
        self.lambda_gate = float(lambda_gate)

    def forward(self, x):
        out_gate = None
        loss_gate = None
        csa_attn = None
        metric_info = {}

        # Path 1: 时序特征 (始终提取)
        x_emb = self.embedding(x)
        temp_feat, temp_seq, series, prior, sigmas = self.temporal_stream(x_emb)

        # Path 2: 变量域特征 (条件提取)
        if self.use_var_domain:
            metric_feat, metric_info = self.metric_stream(x)
            metric_seq = metric_info['all_var_seq']
        else:
            # 补齐维度：如果关闭变量域，使用零向量填充 (B, d_model*3)
            # 注意：根据你 fusion_layer 的定义，这里需要补足到总和 d_model*4
            metric_feat = torch.zeros((x.shape[0], self.d_model * 3)).to(x.device)
            metric_seq = None

        # --- 核心交互逻辑 ---
        if self.use_csa and self.use_var_domain:
            # 开启 CSA：时域与变量域交互
            interacted_temp, csa_attn = self.csa_layer(
                query=temp_seq,
                key=metric_seq,
                value=metric_seq
            )
            temp_seq_interacted = self.post_csa_norm(temp_seq + interacted_temp)
            temp_feat_final = torch.mean(temp_seq_interacted, dim=1)
        else:
            # 关闭 CSA：直接使用原始时序池化特征
            temp_feat_final = torch.mean(temp_seq, dim=1)

        # --- 融合逻辑 ---
        if self.use_gated_fusion and self.use_var_domain:
            # 门控模式 (仅在变量域存在时有意义)
            temp_h = self.temp_proj(temp_feat_final)
            metric_h = self.metric_proj(metric_feat)
            g = self.gate_net(torch.cat([temp_h, metric_h], dim=1))
            fused_feat = g * temp_h + (1.0 - g) * metric_h
            if self.training and self.lambda_gate > 0:
                loss_gate = self.lambda_gate * torch.mean(g * (1 - g))
            out_gate = g.detach()
        else:
            # 拼接模式
            # temp_feat_final (d_model) + metric_feat (3 * d_model) = d_model * 4
            combined = torch.cat([temp_feat_final, metric_feat], dim=1)
            fused_feat = self.fusion_layer(combined)

        # --- 输出头 ---
        logits = self.cls_head(fused_feat)
        proj_feat = self.proj_head(fused_feat)

        fused_for_bg = self.grl(fused_feat) if self.use_grl else fused_feat
        logits_bg = self.bg_cls_head(fused_for_bg)

        if self.output_attention:
            return {
                "logits": logits,
                "logits_bg": logits_bg,
                "proj_feat": proj_feat,
                "series": series,
                "prior": prior,
                "sigmas": sigmas,
                "metric_weights": metric_info.get('weights', None),
                "loss_gate": loss_gate,
                "csa_attn": csa_attn,
                "gate": out_gate,
            }
        return logits, logits_bg
