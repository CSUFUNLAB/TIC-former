import numpy as np
from ticformer.c2_history import smooth
from ticformer.c2_stable import trailing
GATE = ["rate", "timing", "retry_sizes", "transitions"]
def pool(raw, n, width):
 if not width:
  return smooth(raw, n)
 if width == 1:
  return raw
 return trailing(raw.reshape(len(raw), -1), n, width).reshape(raw.shape)
def change_lengths(raw, lengths, multiplier=2.5):
 if sum(lengths) != len(raw) or min(lengths) < 1 or not np.isfinite(raw).all():
  raise ValueError("Invalid stream")
 result = []
 start = 0
 for count in lengths:
  x = np.tanh(raw[start:start + count] * 0.25)
  delta = np.sqrt(np.mean(np.diff(x, axis=0) ** 2, axis=(1, 2)))
  if len(delta) > 10:
   prev = np.lib.stride_tricks.sliding_window_view(np.pad(delta, (51, 0)), 51)[:-1]
   ref = np.median(prev, axis=1)
   for j in range(10, min(51, len(delta))):
    ref[j] = np.median(delta[:j])
   cuts = np.flatnonzero(delta[10:] > multiplier * ref[10:].clip(0.001)) + 11
   result.extend(np.diff(np.r_[0, cuts, count]).tolist())
  else:
   result.append(count)
  start += count
 return result
