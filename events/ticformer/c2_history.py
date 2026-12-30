import numpy as np
from scipy.special import logsumexp
from ticformer.c2_align import design
def raw_scores(x,p):
 h=design(x,p)
 det=h@p["det_w"]+p["det_b"]
 typ=h@p["type_w"]+p["type_b"]
 prototype=(h@p["proto_w"]+p["proto_b"]).reshape(len(x),-1,7)
 pooled=logsumexp(prototype,axis=1)
 return np.column_stack([det[:,1:].max(1)-det[:,0],typ,pooled[:,1:].max(1)-pooled[:,0],pooled[:,1:]])
def smooth(x,lengths):
 if sum(lengths)!=len(x) or min(lengths)<1: raise ValueError("Invalid stream boundaries")
 out=np.empty_like(x,dtype=float)
 start=0
 for n in lengths:
  z=x[start:start+n]
  prefix=np.cumsum(z,axis=0,dtype=float)
  result=0.20*z
  for width,weight in [(11,0.30),(51,0.50)]:
   sums=prefix.copy()
   sums[width:]-=prefix[:-width]
   count=np.minimum(np.arange(1,n+1),width)
   result+=weight*sums/count.reshape((n,)+(1,)*(z.ndim-1))
  out[start:start+n]=result
  start+=n
 return out
