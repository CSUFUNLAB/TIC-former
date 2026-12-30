import numpy as np
from ticformer.c2_history import raw_scores
def sequences(x, keys, model):
 out = []
 for k in keys:
  with np.load(model / (k + ".npz"), allow_pickle=False) as p:
   out.append(raw_scores(x[k], dict(p))[:, :7])
 return np.stack(out, axis=1).astype(np.float32)
