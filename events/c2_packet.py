import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from ticformer.c2_packet import make_windows, window_views, segments
MANIFEST = Path(__file__).resolve().parents[1] / "A/manifest.csv"
LOADS = ("bg2M", "bg10M", "bg20M", "bg35M")
def prepare(a, extract=window_views):
 from prepare import BASE24_FEATURES, EXPECTED, LABELS
 manifest = pd.read_csv(MANIFEST)
 checks = dict(zip(manifest.filename, manifest.sha256))
 a.cache.mkdir(parents=True, exist_ok=False)
 for d, domain in enumerate(LOADS):
  for y, label in enumerate(LABELS):
   path, = a.data.glob("exp_" + label + "_*_" + domain + "_round1_merged_kpi.csv")
   if hashlib.sha256(path.read_bytes()).hexdigest() != checks[path.name]:
    raise ValueError("Unexpected CSV contents")
   frame = pd.read_csv(path).iloc[10:]
   if len(frame) - 9 != EXPECTED[y][d] or not frame.label.eq(label).all() or not frame.bg_bw.eq(domain[2:]).all():
    raise ValueError("Unexpected label, length or load")
   rows = frame[BASE24_FEATURES].to_numpy(dtype=float)
   extra = None
   if a.capture:
    with np.load(a.capture / (path.name[4:-len("_merged_kpi.csv")] + ".npz"), allow_pickle=False) as z:
     extra = dict(zip(z["columns"], make_windows(z["values"][10:].astype(float)).transpose(2, 0, 1)))
   f = extract(make_windows(rows), extra)
   for part, sl in segments(len(rows)).items():
    np.savez(a.cache / f"{domain}_{y}_{part}.npz", **{k: v[sl] for k, v in f.items()})
def load(cache, domains, part, views, lengths=None):
 X = {v: [] for v in views}
 Y, D = [], []
 for c in range(7):
  for d in domains:
   with np.load(cache / f"{d}_{c}_{part}.npz", allow_pickle=False) as z:
    for v in views:
     X[v].append(z[v])
   n = len(X[views[0]][-1])
   if lengths is not None:
    lengths.append(n)
   Y.extend([c] * n)
   D.extend([LOADS.index(d)] * n)
 return {v: np.vstack(xs) for v, xs in X.items()}, np.array(Y), np.array(D)
