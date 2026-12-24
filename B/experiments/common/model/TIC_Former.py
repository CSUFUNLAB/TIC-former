import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from model.embed import DataEmbedding
from model.TemporalTransformer import TemporalStream
from model.Metric_patch import MetricStream
from utils.grl import GRL


class TIC_Former(nn.Module):
    @classmethod
    def for_protocol(cls, protocol, *, event_scale=None, use_csa=False):
        if protocol not in ("C1", "C2", "C2-direct"):
            raise ValueError("Expected C1, C2 or C2-direct")
        if event_scale is not None and (protocol != "C1" or not np.isfinite(event_scale)):
            raise ValueError("Only C1 uses a finite event scale")
        encoder = cls(win_size=10, enc_in=36, c_out=8, num_bg_classes=4,
                      d_model=32, n_heads=4, e_layers=1, d_ff=96, dropout=.1,
                      patch_len=8, stride=2, phy_len=12, mac_len=18, app_len=6,
                      use_csa=use_csa, use_gated_fusion=True, lambda_gate=.001)
        if protocol == "C2":
            return ContextTIC(encoder)
        if protocol == "C2-direct":
            return ConditionalTIC(encoder)
        net = ConditionalTIC(encoder)
        return net if event_scale is None else EventResidual(net, event_scale)

    @staticmethod
    def combine_c2(gaps, votes, lengths, scale):
        if (gaps.ndim != 2 or votes.ndim != 3 or votes.shape[1:] != (gaps.shape[1], 6)
                or not len(gaps) or not len(votes) or not len(lengths)
                or not np.isfinite(scale) or not np.isfinite(votes).all()):
            raise ValueError("Invalid C2 branch scores")
        margin = gaps.mean(0) - scale * _uncertainty(gaps, lengths)
        alarm = _confirm(margin, lengths)
        return alarm * (votes.mean(0).argmax(1) + 1)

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
                 use_var_domain: bool = True,
                 use_csa: bool = True,
                 use_gated_fusion: bool = False,
                 lambda_gate: float = 0.0,
                 ):
        super(TIC_Former, self).__init__()
        self.output_attention = output_attention
        self.d_model = d_model

        self.use_var_domain = use_var_domain
        self.use_csa = use_csa
        self.use_gated_fusion = bool(use_gated_fusion)
        self.lambda_gate = float(lambda_gate)

        curr_idx = 0
        self.phy_indices = list(range(curr_idx, curr_idx + phy_len))
        curr_idx += phy_len
        self.mac_indices = list(range(curr_idx, curr_idx + mac_len))
        curr_idx += mac_len
        self.app_indices = list(range(curr_idx, curr_idx + app_len))

        self.embedding = DataEmbedding(enc_in, d_model, dropout)

        self.temporal_stream = TemporalStream(
            win_size=win_size, d_model=d_model, n_heads=n_heads,
            e_layers=e_layers, d_ff=d_ff, dropout=dropout,
            activation=activation, output_attention=output_attention
        )

        if self.use_var_domain:
            self.metric_stream = MetricStream(
                win_size=win_size, enc_in=enc_in, d_model=d_model,
                n_heads=n_heads, dropout=dropout,
                phy_indices=self.phy_indices, mac_indices=self.mac_indices, app_indices=self.app_indices,
                patch_len=patch_len, stride=stride
            )

        self.use_grl = False
        self.grl = GRL(lambd=1.0)

        self.fusion_dim = d_model * 4
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.fusion_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        if self.use_gated_fusion:
            self.temp_proj = nn.Linear(d_model, d_model)
            self.metric_proj = nn.Linear(d_model * 3, d_model)
            self.gate_net = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.Sigmoid()
            )

        if self.use_csa:
            self.csa_layer = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=n_heads,
                dropout=dropout,
                batch_first=True
            )
            self.post_csa_norm = nn.LayerNorm(d_model)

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

    def forward(self, x, context=None):
        out_gate = None
        loss_gate = None
        csa_attn = None
        metric_info = {}

        x_emb = self.embedding(x)
        if context is not None:
            if context.shape != x_emb.shape:
                raise ValueError("Context must match the temporal tokens")
            x_emb = x_emb + context
        temp_feat, temp_seq, series, prior, sigmas = self.temporal_stream(x_emb)

        if self.use_var_domain:
            metric_feat, metric_info = self.metric_stream(x)
            metric_seq = metric_info['all_var_seq']
        else:
            metric_feat = torch.zeros((x.shape[0], self.d_model * 3)).to(x.device)
            metric_seq = None

        if self.use_csa and self.use_var_domain:
            interacted_temp, csa_attn = self.csa_layer(
                query=temp_seq,
                key=metric_seq,
                value=metric_seq
            )
            temp_seq_interacted = self.post_csa_norm(temp_seq + interacted_temp)
            temp_feat_final = torch.mean(temp_seq_interacted, dim=1)
        else:
            temp_feat_final = torch.mean(temp_seq, dim=1)

        if self.use_gated_fusion and self.use_var_domain:
            temp_h = self.temp_proj(temp_feat_final)
            metric_h = self.metric_proj(metric_feat)
            g = self.gate_net(torch.cat([temp_h, metric_h], dim=1))
            fused_feat = g * temp_h + (1.0 - g) * metric_h
            if self.training and self.lambda_gate > 0:
                loss_gate = self.lambda_gate * torch.mean(g * (1 - g))
            out_gate = g.detach()
        else:
            combined = torch.cat([temp_feat_final, metric_feat], dim=1)
            fused_feat = self.fusion_layer(combined)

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


class ConditionalTIC(nn.Module):
    def __init__(self, encoder, classes=7):
        super().__init__()
        self.classes = classes
        first, _, last = encoder.bg_cls_head
        encoder.bg_cls_head = nn.Identity()
        self.encoder = encoder
        self.domain_head = nn.Sequential(nn.Linear(first.in_features + classes, first.out_features),
                                         nn.ReLU(), last)

    def set_grl(self, enabled, coefficient):
        self.encoder.set_grl(enabled, coefficient)

    def forward(self, x, labels=None, context=None):
        if self.training and labels is None:
            raise ValueError("Conditional training requires source task labels")
        if not self.training and labels is not None:
            raise ValueError("No labels in inference")
        result = self.encoder(x, context=context)
        feature = result.pop("logits_bg")
        if self.training:
            onehot = F.one_hot(labels, self.classes).to(feature.dtype)
            result["logits_bg"] = self.domain_head(torch.cat([feature, onehot], 1))
        return result


class ContextTIC(ConditionalTIC):
    def __init__(self, encoder):
        super().__init__(encoder)
        self.context = nn.Sequential(nn.Linear(36, 32), nn.LayerNorm(32),
                                     nn.GELU(), nn.Linear(32, 32))

    def forward(self, x, labels=None):
        ctx = self.context(torch.asinh(x[:, :, 36:])).mean(1, keepdim=True)
        return super().forward(x[:, :, :36], labels, context=ctx.expand(-1, 10, -1))


def event_prior(x):
    if x.ndim!=3 or x.shape[1:]!=(10,36):
        raise ValueError("Expected ten event blocks")
    z = x.mean(1)
    gap = .65*torch.minimum(z[:,0],z[:,2]) + .35*z[:,1]
    types = z[:,6:].reshape(-1,5,6).mean(1)
    return torch.cat([-.5*gap[:,None],.5*gap[:,None],types],1)


class EventResidual(torch.nn.Module):
    def __init__(self, net, scale=1.0):
        super().__init__()
        self.net = net
        self.scale = float(scale)

    def forward(self,x,*args):
        result = self.net(x,*args)
        result["logits"] = event_prior(x) + self.scale * result["logits"]
        return result

    def objective(self,*args):
        return self.net.objective(*args)

    def set_grl(self,*args):
        self.net.set_grl(*args)


BASELINES = ("dlinear","timesnet","itransformer","timemixer","seed","softshape","aptf")


def lag_features(x):
    if x.ndim!=3 or x.shape[1:]!=(10,37):
        raise ValueError("Expected ten bins, with clock last")
    v = x[:,:,:36]
    mu = v.mean(1)
    centered = v-mu[:,None,:]
    variance = centered.square().mean(1)
    diff = (v[:,1:]-v[:,:-1]).square().mean(1)
    lag = (centered[:,1:]*centered[:,:-1]).mean(1)/(variance+.01)
    return torch.cat((mu,variance.sqrt().log1p(),diff.sqrt().log1p(),lag),1)


class LagHead(nn.Module):
    def __init__(self,base,train):
        super().__init__()
        from ticformer.comparisons import Adapter
        if not isinstance(base,Adapter) or base.name not in BASELINES:
            raise ValueError("Only the seven published C1 baselines are supported")
        self.base = base
        self.epoch = 0
        with torch.no_grad():
            stats = lag_features(train)
            if not len(stats) or not torch.isfinite(stats).all():
                raise ValueError("Invalid training statistics")
            std,mu = torch.std_mean(stats,dim=0,unbiased=False)
        self.register_buffer("center",mu)
        self.register_buffer("inv",torch.where(std>1e-5,1/std,0.))
        self.weight = nn.Parameter(torch.zeros(8,144))
        self.bias = nn.Parameter(torch.zeros(8))

    def forward(self,x,*args):
        if getattr(self.base,"name",None)=="softshape":
            self.base.epoch = self.epoch
        out = self.base(x,*args)
        stats = torch.tanh((lag_features(x)-self.center)*self.inv)
        out["logits"] = out["logits"]+nn.functional.linear(stats,self.weight,self.bias)
        return out

    def objective(self,*args):
        return self.base.objective(*args)


def _confirm(gap, lengths, steps=10):
    if min(lengths) < 1 or sum(lengths) != len(gap) or steps < 1 or not np.isfinite(gap).all():
        raise ValueError("Bad stream")
    out = np.empty(len(gap), bool)
    for b, e in zip(np.r_[0, np.cumsum(lengths)[:-1]], np.cumsum(lengths)):
        t = np.arange(e-b)
        last_clear = np.maximum.accumulate(np.where(gap[b:e] < 0, t, -steps))
        out[b:e] = t-last_clear >= steps
    return out


def _uncertainty(gaps, lengths):
    g = gaps.mean(0)
    var = np.empty(len(g))
    for b, e in zip(np.r_[0, np.cumsum(lengths)[:-1]], np.cumsum(lengths)):
        x = g[b:e].astype(float)
        r = np.arange(1, 1+len(x))
        l = np.maximum(0, r-51)
        def avg(z):
            p = np.r_[0., z.cumsum()]
            return (p[r]-p[l])/(r-l)
        var[b:e] = np.maximum(0, avg(x*x)-avg(x)**2)
    return np.sqrt(var + gaps.var(0))
