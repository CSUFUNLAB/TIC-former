"""Training-only perturbations in the structural model's layer order."""
import torch


def layer_mask(widths,seed):
    """Create a label-free, training-only mask on 36 KPI columns plus time."""
    if len(widths)!=3 or min(widths)<1 or sum(widths)!=36:
        raise ValueError("Expected three KPI layers excluding time")
    layers = torch.arange(3).repeat_interleave(torch.tensor(widths))
    rng = torch.Generator().manual_seed(seed+1)

    def apply(batch):
        if batch.ndim!=3 or batch.shape[1:]!=(10,37):
            raise ValueError("Expected ordered 10 x 37 windows")
        chosen = torch.randint(6,(len(batch),1),generator=rng)
        v = batch[:,:,:36].masked_fill((chosen==layers)[:,None,:],0.)
        return torch.cat((v,batch[:,:,36:]),dim=2)

    return apply


def shift_app(batch,lag):
    if (batch.ndim!=3 or batch.shape[1:]!=(10,37) or lag.shape!=(len(batch),)
            or lag.dtype!=torch.long or (lag.abs()>1).any()):
        raise ValueError("Expected ordered windows and one signed step per example")
    # The final column is time, not an application measurement.
    index = (torch.arange(10,device=batch.device)+lag[:,None]).clamp(0,9)
    app = batch[:,:,30:36].gather(1,index[:,:,None].expand(-1,-1,6))
    return torch.cat((batch[:,:,:30],app,batch[:,:,36:]),dim=2)


def lag_mask(widths,seed):
    if tuple(widths)!=(12,18,6):
        raise ValueError("Unexpected ordered layer widths")
    rng = torch.Generator().manual_seed(seed+419)
    mask = layer_mask(widths,seed)

    def apply(batch):
        lag = torch.randint(2,(len(batch),2),generator=rng).sum(1)-1
        return mask(shift_app(batch,lag))

    return apply


def layer_noise(x, y, d, widths, *, shift, hide, seed):
    if (len(widths)!=3 or min(widths)<1 or sum(widths)!=36
            or x.shape!=(len(y),10,37) or y.ndim!=1 or d.shape!=y.shape
            or not (shift or hide) or not torch.isfinite(x).all()):
        raise ValueError("Expected three layers, time and finite training windows")
    domains = d.unique()
    if len(domains)!=2 or any(set(y[d==k].tolist())!=set(range(7)) for k in domains):
        raise ValueError("Expected two complete source domains")
    if hide:
        mask = layer_mask(widths,seed)
        if not shift:
            return mask
    layers = torch.arange(3).repeat_interleave(torch.tensor(widths))
    levels = x[:,:,:36].mean(1)
    centers = torch.stack([torch.stack([levels[(d==k)&(y==c)].mean(0)
                                        for c in range(7)]) for k in domains])
    directions = centers[1]-centers[0]
    shift_rng = torch.Generator().manual_seed(seed)

    def perturb(batch):
        # Draw the nuisance class independently of the example being trained.
        v = batch[:,:,:36]
        n = len(batch)
        cls = torch.randint(7,(n,),generator=shift_rng)
        strength = torch.rand(n,3,generator=shift_rng)*2-1
        v = v + (strength[:,layers]*directions[cls])[:,None,:]
        shifted = torch.cat((v,batch[:,:,36:]),dim=2)
        return mask(shifted) if hide else shifted

    return perturb
