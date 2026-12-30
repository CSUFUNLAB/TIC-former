import json
import numpy as np
from c2_align import EXTRA, KPI
from c2_history import read
from c2_joint_data import sequences
from c2_moments import read_new
from c2_packet import LOADS, load
from ticformer.c2_moments import POWER
from ticformer.c2_profile import KEYS
BASE = ["target", "relative", "radio", "frame", "quality", "medium", "timing", "mcs", "rate",
  "change", "power", "offsets", "service", "coupling", "shares", "shape"]
POWER_KEYS = BASE + list(POWER)
BANK = POWER_KEYS + list(KEYS)
def main_data(a, domains, part):
 n = []
 x, y, d = load(a.profile, domains, part, KEYS, n)
 if part == "test":
  old, yo, do, no = read(a, domains, part)
  x.update(old)
  for u, v in ((yo, y), (do, d), (no, n)):
   np.testing.assert_array_equal(u, v)
 extra, ye, de, ne = read_new(a, domains, part)
 for u, v in ((ye, y), (de, d), (ne, n)):
  np.testing.assert_array_equal(u, v)
 x.update({k: extra[k] for k in POWER})
 return x, y, d, n
def v15(a, sub):
 cfg = json.loads((a.base / sub / "moments.json").read_text())
 if (str(cfg["seed"]) != sub.parent.name or cfg["held"] != sub.name or
   cfg["sources"] != [s for s in LOADS if s != sub.name]):
  raise ValueError("Base split mismatch")
 return cfg["models"]["extended"]
def score_bank(x, base, root):
 return np.concatenate([sequences(x, POWER_KEYS, base), sequences(x, KEYS, root)], 1)
