import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):

    def __init__(self, win_size, d_model, patch_len=16, stride=8, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride

        if win_size < patch_len:
            self.num_patches = 1
            self.patch_len = win_size
            self.patch_proj = nn.Linear(win_size, d_model)
        else:
            self.num_patches = (win_size - patch_len) // stride + 1
            self.patch_proj = nn.Linear(patch_len, d_model)

        self.aggregator = nn.Sequential(
            nn.Linear(self.num_patches * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        B, D, T = x.shape

        if T < self.patch_len:
            x_padded = F.pad(x, (0, self.patch_len - T))
            patches = x_padded.unsqueeze(2)
        elif self.num_patches == 1 and T == self.patch_len:
            patches = x.unsqueeze(2)
        else:
            patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)

        patch_emb = self.patch_proj(patches)

        flat = patch_emb.reshape(B, D, -1)

        out = self.aggregator(flat)

        return out


class CrossLayerBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super(CrossLayerBlock, self).__init__()

        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)

        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.gate = nn.Parameter(torch.zeros(1))
        self.norm2 = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model)
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_upper, x_lower):
        q = x_upper
        x2, _ = self.self_attn(q, q, q)
        x_upper = self.norm1(x_upper + self.dropout(x2))

        x2, attn_weights = self.cross_attn(query=x_upper, key=x_lower, value=x_lower)

        x_upper = self.norm2(x_upper + self.gate * self.dropout(x2))

        x2 = self.ff(x_upper)
        x_upper = self.norm3(x_upper + self.dropout(x2))

        return x_upper, attn_weights


class MetricStream(nn.Module):
    def __init__(self, win_size, enc_in, d_model=512, n_heads=8, dropout=0.0,
                 phy_indices=None, mac_indices=None, app_indices=None,
                 patch_len=16, stride=8):
        super(MetricStream, self).__init__()

        self.phy_idx = phy_indices
        self.mac_idx = mac_indices
        self.app_idx = app_indices

        if self.phy_idx is None: self.phy_idx = []
        if self.mac_idx is None: self.mac_idx = []
        if self.app_idx is None: self.app_idx = []

        self.patch_embedding = PatchEmbedding(win_size, d_model, patch_len, stride, dropout)

        self.var_pos_emb = nn.Parameter(torch.randn(1, enc_in, d_model))

        self.phy_layer = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.phy_norm = nn.LayerNorm(d_model)

        self.mac_layer = CrossLayerBlock(d_model, n_heads, dropout)

        self.app_layer = CrossLayerBlock(d_model, n_heads, dropout)

        self.pool_net = nn.Sequential(
            nn.Linear(d_model, 1),
            nn.Tanh()
        )

    def attention_pooling(self, x):
        if x.size(1) == 0:
            return torch.zeros(x.size(0), x.size(2)).to(x.device), None

        scores = self.pool_net(x)
        weights = F.softmax(scores, dim=1)
        feat = torch.sum(x * weights, dim=1)
        return feat, weights

    def forward(self, x_raw):

        x_input = x_raw.permute(0, 2, 1)

        x_emb = self.patch_embedding(x_input)

        x_emb = x_emb + self.var_pos_emb

        h_phy = x_emb[:, self.phy_idx, :]
        h_mac = x_emb[:, self.mac_idx, :]
        h_app = x_emb[:, self.app_idx, :]


        if h_phy.size(1) > 0:
            phy_out, _ = self.phy_layer(h_phy, h_phy, h_phy)
            phy_out = self.phy_norm(h_phy + phy_out)
        else:
            phy_out = torch.zeros_like(h_phy)

        if h_mac.size(1) > 0:
            if h_phy.size(1) > 0:
                mac_out, mac_phy_attn = self.mac_layer(x_upper=h_mac, x_lower=phy_out)
            else:
                mac_out = h_mac
                mac_phy_attn = None
        else:
            mac_out = torch.zeros_like(h_mac)
            mac_phy_attn = None

        if h_app.size(1) > 0:
            if h_mac.size(1) > 0:
                app_out, app_mac_attn = self.app_layer(x_upper=h_app, x_lower=mac_out)
            else:
                if h_phy.size(1) > 0:
                    app_out, app_mac_attn = self.app_layer(x_upper=h_app, x_lower=phy_out)
                else:
                    app_out = h_app
                    app_mac_attn = None
        else:
            app_out = torch.zeros_like(h_app)
            app_mac_attn = None

        feat_phy, w_phy = self.attention_pooling(phy_out)
        feat_mac, w_mac = self.attention_pooling(mac_out)
        feat_app, w_app = self.attention_pooling(app_out)

        final_feat = torch.cat([feat_phy, feat_mac, feat_app], dim=1)
        all_var_seq = torch.cat([phy_out, mac_out, app_out], dim=1)

        return final_feat, {
            'all_var_seq': all_var_seq,
            'mac_phy_attn': mac_phy_attn,
            'app_mac_attn': app_mac_attn,
            'weights': (w_phy, w_mac, w_app)
        }
