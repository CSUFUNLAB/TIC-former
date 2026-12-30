import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from c2_events import BANK, KEYS, LOADS, WIDTHS, change_lengths, event_scores, load, main_data, pool, predict, score_bank, v15
MODES = (*WIDTHS, "rare")
CONFIGS = ("v16","type_only","gate_only","fusion")
def infer(raw,extra,n,spec,cfg,old,mode):
 if not np.isfinite(raw).all() or not np.isfinite(extra).all() or len(extra)!=len(raw):
  raise ValueError("Invalid event scores")
 if mode=="rare":
  n = change_lengths(raw,n,multiplier=3.5)
  mode = "long"
 gaps,votes = predict(raw,extra,n,spec,cfg,old,mode)
 lengths = change_lengths(raw,n) if mode=="adapt" else n
 pooled = pool(raw,lengths,WIDTHS[mode])
 evidence = np.minimum(pooled[:,BANK.index("timing"),0],pooled[:,BANK.index("tails"),0])
 from scipy.special import expit
 backup = expit(evidence)-2/3
 fused = np.maximum(gaps["base"],backup)
 dual = softmax(pooled[:,BANK.index("dual_a"),1:],axis=1)
 kind = .75*votes["reply"]+.25*dual
 return {"v16":(gaps["base"],votes["base"]), "type_only":(gaps["base"],kind),
   "gate_only":(fused,votes["base"]), "fusion":(fused,kind)}
def configs(a,sub):
 cfg = json.loads((a.runs/sub/"events.json").read_text())
 old = json.loads((a.consensus/sub/"consensus.json").read_text())
 for p in (cfg,old):
  if (str(p["seed"])!=sub.parent.name or p["held"]!=sub.name or
    p["sources"]!=[j for j in LOADS if j!=sub.name]):
   raise ValueError("Incorrect split")
 return v15(a,sub)["power"],cfg,old
