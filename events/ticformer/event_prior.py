"""Shared event skip connection for the V21 matched comparison."""
import torch


def event_prior(x):
    if x.ndim!=3 or x.shape[1:]!=(10,36):
        raise ValueError("Expected ten event blocks")
    z = x.mean(1)
    # Pool timing and tail margins conservatively before adding rate evidence.
    gap = .65*torch.minimum(z[:,0],z[:,2]) + .35*z[:,1]
    types = z[:,6:].reshape(-1,5,6).mean(1)
    return torch.cat([-.5*gap[:,None],.5*gap[:,None],types],1)


class EventResidual(torch.nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net = net

    def forward(self,x,*args):
        result = self.net(x,*args)
        result["logits"] = result["logits"] + event_prior(x)
        return result

    def objective(self,*args):
        return self.net.objective(*args)

    def set_grl(self,*args):
        self.net.set_grl(*args)
