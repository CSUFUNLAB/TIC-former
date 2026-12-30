from types import SimpleNamespace
import numpy as np
def paths(root, data):
 return SimpleNamespace(base=root / "moment_models", models=root / "profile_models",
       consensus=root / "consensus_models", runs=root / "event_models",
       events=data / "c2_v17", cache=data / "c2_v11", extra=data / "c2_v15",
       profile=data / "c2_v16", kpi_only=False)
def confirm(gap, lengths, steps=10):
 if min(lengths) < 1 or sum(lengths) != len(gap) or steps < 1 or not np.isfinite(gap).all():
  raise ValueError("Bad stream")
 out = np.empty(len(gap), bool)
 for b, e in zip(np.r_[0, np.cumsum(lengths)[:-1]], np.cumsum(lengths)):
  t = np.arange(e - b)
  last_clear = np.maximum.accumulate(np.where(gap[b:e] < 0, t, -steps))
  out[b:e] = t - last_clear >= steps
 return out
def uncertainty(gaps, lengths):
 g = gaps.mean(0)
 var = np.empty(len(g))
 for b, e in zip(np.r_[0, np.cumsum(lengths)[:-1]], np.cumsum(lengths)):
  x = g[b:e].astype(float)
  r = np.arange(1, 1 + len(x))
  l = np.maximum(0, r - 51)
  def avg(z):
   p = np.r_[0.0, z.cumsum()]
   return (p[r] - p[l]) / (r - l)
  var[b:e] = np.maximum(0, avg(x * x) - avg(x) ** 2)
 return np.sqrt(var + gaps.var(0))
def combined(gaps, lengths, scale):
 if not np.isfinite(scale) or scale < 0 or not np.isfinite(gaps).all():
  raise ValueError("Invalid alarm settings")
 return confirm(gaps.mean(0) - scale * uncertainty(gaps, lengths), lengths)
def calibrate(gaps, n, y, d):
 g, u = gaps.mean(0), uncertainty(gaps, n)
 tests = []
 for scale in (0.0, 0.25, 0.5, 1.0):
  alarms = g >= scale * u
  rates = []
  for dom in np.unique(d):
   ok, jam = (d == dom) & (y == 0), (d == dom) & (y > 0)
   rates.append([alarms[ok].mean(), 1 - alarms[jam].mean()])
  far, fnr = np.asarray(rates).T
  if not tests:
   initial = fnr
  tests.append(dict(scale=scale, far=far.tolist(), fnr=fnr.tolist(),
       eligible=bool(np.all(fnr <= initial + 0.01)),
       cost=float((far + fnr).mean())))
 return min((t for t in tests if t["eligible"]), key=lambda t: t["cost"])["scale"], tests
