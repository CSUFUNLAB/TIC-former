import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 模块 1: Patch Embedding (来自 2025 SOTA 思想)
# 替代了原来的简单 Linear 投影
# ==========================================
class PatchEmbedding(nn.Module):
    """
    将时间序列切片 (Patching) 并映射为特征向量。
    相比简单的 Linear(T -> D)，Patching 能保留局部微观波形特征。
    """

    def __init__(self, win_size, d_model, patch_len=16, stride=8, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride

        # 计算 Patch 数量
        # 公式: (L - P) / S + 1
        if win_size < patch_len:
            self.num_patches = 1
            # 如果窗口小于 patch_len，则 patch_len 自动适应为窗口大小
            self.patch_len = win_size
            self.patch_proj = nn.Linear(win_size, d_model)
        else:
            self.num_patches = (win_size - patch_len) // stride + 1
            # 1. 对每个 Patch 进行投影
            self.patch_proj = nn.Linear(patch_len, d_model)

        # 2. 聚合层: 将所有 Patch 的特征融合为一个向量
        # 输入: num_patches * d_model -> 输出: d_model
        # 这一步是为了让每个 KPI 最终还是只对应一个向量，方便后续做跨层注意力
        self.aggregator = nn.Sequential(
            nn.Linear(self.num_patches * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # x: [Batch, Dim, Time]
        B, D, T = x.shape

        # 1. Unfold (切片)
        if T < self.patch_len:
            # 处理极短序列的情况，虽然理论上不应发生，但为了鲁棒性
            x_padded = F.pad(x, (0, self.patch_len - T))
            patches = x_padded.unsqueeze(2)  # [B, Dim, 1, Patch_Len]
        elif self.num_patches == 1 and T == self.patch_len:
            patches = x.unsqueeze(2)
        else:
            # 输出: [B, Dim, Num_Patches, Patch_Len]
            patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)

        # 2. Project (投影)
        # [B, Dim, Num_Patches, d_model]
        patch_emb = self.patch_proj(patches)

        # 3. Flatten (展平)
        # [B, Dim, Num_Patches * d_model]
        flat = patch_emb.reshape(B, D, -1)

        # 4. Aggregate (聚合)
        # [B, Dim, d_model]
        out = self.aggregator(flat)

        return out


# ==========================================
# 模块 2: 跨层交互块 (你的核心物理创新)
# Decoder 风格: Self-Attn + Cross-Attn
# ==========================================
class CrossLayerBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super(CrossLayerBlock, self).__init__()

        # Self-Attention: 理解层内状态 (拥塞感知)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)

        # Cross-Attention: 查询下层因果 (干扰感知)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        # gate：增加门控参数，实现因果约束
        # 初始值为 0，意味着开始训练时先相信上层自己，慢慢学习引入下层信息
        self.gate = nn.Parameter(torch.zeros(1))
        self.norm2 = nn.LayerNorm(d_model)

        # Feed Forward
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model)
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_upper, x_lower):
        # 1. Self-Attention
        q = x_upper
        x2, _ = self.self_attn(q, q, q)
        x_upper = self.norm1(x_upper + self.dropout(x2))

        # 2. Cross-Attention (Query=Upper, Key/Value=Lower)
        x2, attn_weights = self.cross_attn(query=x_upper, key=x_lower, value=x_lower)

        # 如果下层全是噪声，模型可以学习将 gate 置为 0 (或者很小的值)
        x_upper = self.norm2(x_upper + self.gate * self.dropout(x2))

        # 3. Feed Forward
        x2 = self.ff(x_upper)
        x_upper = self.norm3(x_upper + self.dropout(x2))

        return x_upper, attn_weights


# ==========================================
# 主模块: Metric Stream (融合版)
# ==========================================
class MetricStream(nn.Module):
    def __init__(self, win_size, enc_in, d_model=512, n_heads=8, dropout=0.0,
                 phy_indices=None, mac_indices=None, app_indices=None,
                 patch_len=16, stride=8):  # 新增 enc_in 和 patch 参数
        super(MetricStream, self).__init__()

        # 默认处理：如果索引为空，则根据 enc_in 自动分配或报错
        # 这里为了兼容之前的逻辑，必须要求传入索引
        self.phy_idx = phy_indices
        self.mac_idx = mac_indices
        self.app_idx = app_indices

        # 鲁棒性检查：确保索引不为空，或者至少有一个默认值
        if self.phy_idx is None: self.phy_idx = []
        if self.mac_idx is None: self.mac_idx = []
        if self.app_idx is None: self.app_idx = []

        # --- 改动点 1: 使用 PatchEmbedding 替代 Linear ---
        # 这让特征提取更精细，符合 2025 SOTA 趋势
        self.patch_embedding = PatchEmbedding(win_size, d_model, patch_len, stride, dropout)

        # 变量位置编码
        # 注意：这里我们只需要给每个层级定义位置编码，不需要给每个变量定义，或者给总变量定义
        # 这里使用 enc_in 作为总维度
        self.var_pos_emb = nn.Parameter(torch.randn(1, enc_in, d_model))

        # --- 改动点 2: 保持你的分层结构 ---
        # L1: PHY Layer (Base)
        self.phy_layer = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.phy_norm = nn.LayerNorm(d_model)

        # L2: MAC Layer (Cross)
        self.mac_layer = CrossLayerBlock(d_model, n_heads, dropout)

        # L3: APP Layer (Cross)
        self.app_layer = CrossLayerBlock(d_model, n_heads, dropout)

        # Attention Pooling
        self.pool_net = nn.Sequential(
            nn.Linear(d_model, 1),
            nn.Tanh()
        )

    def attention_pooling(self, x):
        # 处理空输入的情况
        if x.size(1) == 0:
            return torch.zeros(x.size(0), x.size(2)).to(x.device), None

        scores = self.pool_net(x)
        weights = F.softmax(scores, dim=1)
        feat = torch.sum(x * weights, dim=1)
        return feat, weights

    def forward(self, x_raw):
        # x_raw: [Batch, Win_Size, Enc_In]

        # 1. 维度转置: [B, T, D] -> [B, D, T]
        x_input = x_raw.permute(0, 2, 1)

        # 2. Patch Embedding (提取波形特征)
        # [B, D, T] -> [B, D, d_model]
        # 这里每个 KPI 已经变成了一个包含丰富波形语义的向量
        x_emb = self.patch_embedding(x_input)

        # 3. 加入位置编码
        # 确保 var_pos_emb 的维度与 x_emb 匹配 (广播机制)
        x_emb = x_emb + self.var_pos_emb

        # 4. 按协议栈拆分数据
        # 使用列表切片或 index_select
        # 注意：如果某个 idx 为空，这里会得到一个 [B, 0, d_model] 的 tensor
        h_phy = x_emb[:, self.phy_idx, :]
        h_mac = x_emb[:, self.mac_idx, :]
        h_app = x_emb[:, self.app_idx, :]

        # 5. 自底向上的因果推理 (Protocol-Aware Flow)

        # --- PHY Layer ---
        if h_phy.size(1) > 0:
            phy_out, _ = self.phy_layer(h_phy, h_phy, h_phy)
            phy_out = self.phy_norm(h_phy + phy_out)
        else:
            # 如果 PHY 为空 (极其罕见，但为了鲁棒性)，初始化为 0
            phy_out = torch.zeros_like(h_phy)

        # --- MAC Layer ---
        # Query=MAC, Key=PHY
        # 必须处理 MAC 或 PHY 为空的情况
        if h_mac.size(1) > 0:
            if h_phy.size(1) > 0:
                mac_out, mac_phy_attn = self.mac_layer(x_upper=h_mac, x_lower=phy_out)
            else:
                # 如果没下层信息，就只做 Self-Attention (退化)
                # 这里简单处理：直接透传或者用全 0 代替下层
                # 为了简化代码，这里假设 PHY 总是存在的。如果 PHY 真的不存在，CrossBlock 会报错
                # 实际工程中可能需要写一个 Fallback 的 Self-Attention Block
                mac_out = h_mac  # 临时占位，或者抛出警告
                mac_phy_attn = None
        else:
            mac_out = torch.zeros_like(h_mac)
            mac_phy_attn = None

        # --- APP Layer ---
        # Query=APP, Key=MAC
        if h_app.size(1) > 0:
            if h_mac.size(1) > 0:
                app_out, app_mac_attn = self.app_layer(x_upper=h_app, x_lower=mac_out)
            else:
                # 如果 MAC 层为空 (就像你现在的数据)，那么 APP 层直接查 PHY 层？
                # 这是一个架构决策。通常如果没有 MAC，APP 应该直接查 PHY。
                # 这是一个 Skip Connection 的思想。
                if h_phy.size(1) > 0:
                    app_out, app_mac_attn = self.app_layer(x_upper=h_app, x_lower=phy_out)  # Skip MAC
                else:
                    app_out = h_app
                    app_mac_attn = None
        else:
            app_out = torch.zeros_like(h_app)
            app_mac_attn = None

        # 6. 融合输出
        feat_phy, w_phy = self.attention_pooling(phy_out)
        feat_mac, w_mac = self.attention_pooling(mac_out)
        feat_app, w_app = self.attention_pooling(app_out)

        # 拼接非空特征
        # 因为后续 Fusion Layer 期望固定的维度 (3 * d_model)，这里必须补全
        # 如果某层为空，pooling 已经返回了全 0 向量，直接拼接即可
        final_feat = torch.cat([feat_phy, feat_mac, feat_app], dim=1)
        all_var_seq = torch.cat([phy_out, mac_out, app_out], dim=1)

        # 返回特征和注意力权重 (用于画论文里的因果图)
        return final_feat, {
            'all_var_seq': all_var_seq,  # 用于中期变量域和时域交互
            'mac_phy_attn': mac_phy_attn,  # 画图：MAC关注PHY哪里
            'app_mac_attn': app_mac_attn,  # 画图：APP关注MAC哪里
            'weights': (w_phy, w_mac, w_app)
        }