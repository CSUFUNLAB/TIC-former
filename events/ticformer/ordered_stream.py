"""Window-complete, protocol-ordered KPI branch for the compact dual encoder."""
import torch
from torch import nn


class OrderedStream(nn.Module):
    def __init__(self, branch, masked=True):
        super().__init__()
        groups = branch.phy_idx, branch.mac_idx, branch.app_idx
        self.groups = tuple(map(len,groups))
        if sum(groups,[])!=list(range(37)) or min(self.groups)<1:
            raise ValueError("Expected 37 contiguous, ordered PHY/MAC/APP tokens")
        self.patch = branch.patch_embedding
        if (self.patch.patch_len,self.patch.stride,self.patch.num_patches)!=(8,2,2):
            raise ValueError("Two overlapping patches must cover the entire 10-row window")
        # Reuse initial weights and the three pooled outputs expected by the gate.
        self.position = branch.var_pos_emb
        self.attention = branch.phy_layer
        self.norm = branch.phy_norm
        # Reinvest the two removed cross-attention blocks in a token-local MLP.
        width = self.position.shape[-1]
        with torch.random.fork_rng(devices=[]):
            self.ff = nn.Sequential(nn.Linear(width,512),nn.GELU(),nn.Dropout(.1),
                                    nn.Linear(512,width))
        self.output = branch.mac_layer.norm3
        self.pool = branch.pool_net
        blocked = torch.ones(37,37,dtype=torch.bool).triu(1) if masked else None
        self.register_buffer("blocked",blocked,persistent=False)

    def forward(self,x):
        if x.ndim!=3 or x.shape[1:]!=(10,37):
            raise ValueError("Expected 10 x 37 windows")
        z = self.patch(x.transpose(1,2)) + self.position
        message,_ = self.attention(z,z,z,attn_mask=self.blocked,need_weights=False)
        z = self.norm(z+message)
        z = self.output(z+self.ff(z))
        blocks = z.split(self.groups,dim=1)
        weights = tuple(self.pool(b).softmax(dim=1) for b in blocks)
        pooled = torch.cat([(b*w).sum(1) for b,w in zip(blocks,weights)],dim=1)
        return pooled,dict(all_var_seq=z,weights=weights)


def attach(model,mode):
    if mode not in ("ordered_v1","free_v1"):
        raise ValueError("Unknown variable encoder")
    model.encoder.metric_stream = OrderedStream(model.encoder.metric_stream,mode=="ordered_v1")
    return model
