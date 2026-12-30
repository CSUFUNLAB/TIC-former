import numpy as np
from scipy.special import expit, softmax
from c2_profile import BANK, POWER_KEYS, LOADS, main_data, score_bank, v15
from c2_consensus import pool, change_lengths, GATE
from c2_packet import load
from prepare import LABELS, EXPECTED
from ticformer.c2_packet import segments
from ticformer.c2_events import GROUPS, counts, gates, types
from ticformer.c2_align import score
WIDTHS = {"local": 1, "history": 0, "long": 151, "adapt": 151}
KEYS = tuple(GROUPS)
def prepare(a):
 a.events.mkdir(parents=True, exist_ok=False)
 for i, fold in enumerate(LOADS):
  for j, name in enumerate(LABELS):
   path, = (a.data / "capture9").glob(f"{name}_*_{fold}_round1.npz")
   x = counts([a.data / f"capture{k}" / path.name for k in (9, 15, 16)])
   n = EXPECTED[j][i]
   if any(len(z) != n for z in x.values()):
    raise ValueError("Unexpected window count")
   for part, sl in segments(n + 9).items():
    np.savez(a.events / f"{fold}_{j}_{part}.npz", **{k: v[sl] for k, v in x.items()})
def event_scores(x, root):
 out = []
 for k in KEYS:
  with np.load(root / (k + ".npz")) as p:
   out.append(score(x[k], dict(p)))
 return np.stack(out, axis=1).astype(np.float32)
def predict(raw, extra, n, spec, cfg, old, tag):
 if spec["keys"] != POWER_KEYS or old["gate"] != GATE:
  raise ValueError("Mismatched views")
 ns = change_lengths(raw, n) if tag == "adapt" else n
 arr = pool(raw, ns, WIDTHS[tag])
 e = pool(extra, ns, WIDTHS[tag])
 votes = softmax(arr[:, :len(POWER_KEYS), 1:], axis=2)
 t = np.einsum("nvc,vc->nc", votes, np.asarray(spec["type_w"]))
 t = 0.75 * t + 0.25 * votes[:, BANK.index("frame")]
 stages = types(t, e)
 old_prob = expit(arr[:, [BANK.index(k) for k in GATE], 0]).mean(1)
 old_tags = ("long", "local", "history") if tag == "adapt" else (tag,)
 gaps = {"base": old_prob - np.mean([old["cuts"][k]["cut"] for k in old_tags])}
 for key, prob in gates(arr, BANK).items():
  gaps[key] = prob - np.mean([cfg["cuts"][k][key]["cut"] for k in old_tags])
 return gaps, stages
