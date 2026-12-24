"""Add source-fitted scalar interval embeddings to a temporal token stream."""
import torch
from torch import nn
import torch.nn.functional as F


class IntervalTokens(nn.Module):
    def __init__(self,base,width,channels=36,bins=16):
        super().__init__()
        self.base=base
        self.channels=channels
        self.bins=bins
        self.register_buffer("cuts",torch.full((channels,bins-1),float("nan")))
        self.weight=nn.Parameter(torch.zeros(channels*bins,width))

    @torch.no_grad()
    def fit(self,x):
        if (x.ndim!=3 or x.shape[1:]!=(10,self.channels+1) or not len(x)
                or not x.isfinite().all() or self.cuts.isfinite().any()):
            raise ValueError("Fit exactly once on finite 10-step training windows")
        # The final acquisition time is contextual, not a quantized measurement.
        data=x[:,:,:self.channels].flatten(0,1)
        q=torch.arange(1,self.bins,device=x.device,dtype=x.dtype)/self.bins
        self.cuts.copy_(torch.quantile(data,q,dim=0).T)

    def forward(self,x):
        if not self.cuts.isfinite().all():
            raise ValueError("Missing fitted interval boundaries")
        values=x[:,:,:self.channels].flatten(0,1).T.contiguous()
        ids=torch.searchsorted(self.cuts,values).T
        # One lookup per feature; summation is over channels, never other windows.
        index=ids+self.bins*torch.arange(self.channels,device=x.device)
        shift=F.embedding_bag(index.contiguous(),self.weight,mode="sum")
        return self.base(x)+shift.view(*x.shape[:2],-1)/(self.channels**.5)


def attach(net):
    if hasattr(net,"temporal"):
        layer=net.temporal
        if layer is None:
            raise ValueError("Cannot add interval tokens without a temporal branch")
        layer.token=IntervalTokens(layer.token,layer.token.out_features)
    else:
        layer=net.embedding
        layer.value_embedding=IntervalTokens(layer.value_embedding,net.d_model)
    return net


def fit_tokens(net,x):
    layer=net.temporal.token if hasattr(net,"temporal") else net.embedding.value_embedding
    layer.fit(x)


def verify_cuts(net,x):
    layer=net.temporal.token if hasattr(net,"temporal") else net.embedding.value_embedding
    expected=IntervalTokens(nn.Identity(),1,layer.channels,layer.bins).to(x)
    expected.fit(x)
    torch.testing.assert_close(layer.cuts,expected.cuts,rtol=0,atol=0)
