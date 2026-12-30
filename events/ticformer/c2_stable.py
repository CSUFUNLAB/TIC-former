import numpy as np
def trailing(x,lengths,width=51):
 if sum(lengths)!=len(x) or min(lengths)<1 or width<1: raise ValueError("Invalid recording boundaries")
 out=np.empty_like(x,dtype=np.float32)
 start=0
 for n in lengths:
  sums=x[start:start+n].cumsum(0,dtype=float)
  sums[width:]-=sums[:-width]
  out[start:start+n]=sums/np.minimum(np.arange(1,n+1),width)[:,None]
  start+=n
 return out
