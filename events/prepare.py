import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE24_FEATURES = [
 "rel_time","target_rssi_mean","target_rssi_std","target_iat_mean","target_iat_std",
 "global_rssi_mean","global_rssi_std","target_rate_mean","target_rate_std",
 "global_is_malformed_mean","global_is_malformed_std","target_retry_bit_mean",
 "target_retry_bit_std","target_nav_duration_mean","target_nav_duration_std",
 "target_pkt_count","global_nav_duration_mean","global_nav_duration_std",
 "global_pkt_count","app_throughput_mbps","app_jitter_ms","app_lost_packets",
 "app_total_packets","app_loss_percent",
]
DERIVED13_FEATURES = [
 "target_rssi_cv","global_rssi_cv","target_rate_cv","target_nav_cv","global_nav_cv",
 "target_rssi_range_proxy","global_rssi_range_proxy","target_rate_range_proxy",
 "target_nav_range_proxy","global_nav_range_proxy","nav_to_rate_ratio",
 "retry_to_rate_ratio","loss_to_pkt_ratio",
]
DOMAINS = ("bg2M","bg10M","bg20M","bg35M")
LABELS = ("clean","type1","type2","type3","type4","type5","type6")
EXPECTED = ((1481,1478,1478,1480),(1478,1480,1479,1479),(1479,1483,1480,1480),(1483,1483,1479,1479),(1481,1482,1483,1481),(1482,1480,1479,1480),(1483,1484,1483,1480))
FEATURES = BASE24_FEATURES + DERIVED13_FEATURES

def features(frame):
 x = frame[BASE24_FEATURES].apply(pd.to_numeric,errors="raise").replace([np.inf,-np.inf],np.nan).fillna(0)
 eps = 1e-6
 for name,base in (("target_rssi","target_rssi"),("global_rssi","global_rssi"),("target_rate","target_rate"),("target_nav","target_nav_duration"),("global_nav","global_nav_duration")):
  x[name+"_cv"] = x[base+"_std"] / (x[base+"_mean"].abs() + eps)
  x[name+"_range_proxy"] = 2 * x[base+"_std"]
 x["nav_to_rate_ratio"] = x.target_nav_duration_mean / (x.target_rate_mean.abs() + eps)
 x["retry_to_rate_ratio"] = x.target_retry_bit_mean / (x.target_rate_mean.abs() + eps)
 x["loss_to_pkt_ratio"] = x.app_lost_packets / (x.app_total_packets + eps)
 return x[FEATURES].to_numpy(dtype=np.float32)

def read_runs(root,transform=features):
 runs,counts,records = {},np.zeros((7,4),dtype=int),0
 for y,label in enumerate(LABELS):
  for d,domain in enumerate(DOMAINS):
   paths = list(root.glob(f"exp_{label}_*_{domain}_round1_merged_kpi.csv"))
   if len(paths) != 1: raise ValueError(f"Expected 1 CSV for {label}/{domain}")
   frame = pd.read_csv(paths[0])
   if "timestamp" in frame: frame = frame.sort_values("timestamp",kind="stable")
   if not frame.label.astype(str).str.lower().eq(label).all(): raise ValueError(f"Bad labels: {paths[0].name}")
   records += len(frame)
   x = transform(frame.iloc[10:])
   counts[y,d],runs[y,d] = len(x) - 9,x
 if records != 41989 or counts.tolist() != [list(r) for r in EXPECTED]:
  raise ValueError(f"Data mismatch: {records}")
 return runs

def windows(x):
 if len(x) < 10: raise ValueError("Segment < 10")
 return np.lib.stride_tricks.sliding_window_view(x,10,axis=0).transpose(0,2,1).copy()

def build_self(data,out,protocol):
 runs = read_runs(data)
 for holdout in ([None] if protocol == "C1" else list(range(4))):
  entries = {k: [] for k in ("train","val","test")}
  for (y,d),x in runs.items():
   n = len(x)
   if holdout is None:
    b = int(0.8 * n); a = int(0.8 * b)
    pieces = {"train": x[:a],"val": x[a:b],"test": x[b:]}
   elif d == holdout:
    pieces = {"test": x}
   else:
    a = int(0.8 * n)
    pieces = {"train": x[:a],"val": x[a:]}
   for split,seg in pieces.items():
    w = windows(seg)
    entries[split].append((w,np.full(len(w),y,np.int64),np.full(len(w),d,np.int64)))
  arrays = {s: tuple(np.concatenate(z) for z in zip(*p)) for s,p in entries.items()}
  scaler = StandardScaler().fit(arrays["train"][0].reshape(-1,37))
  folder = out if holdout is None else out / ("fold_" + DOMAINS[holdout])
  if not folder.exists(): folder.mkdir(parents=True,exist_ok=False)
  for s,(x,y,d) in arrays.items():
   dst = folder / (s + "_data"); dst.mkdir(exist_ok=False)
   np.save(dst / (s + "_X.npy"),scaler.transform(x.reshape(-1,37)).reshape(x.shape).astype(np.float32))
   np.save(dst / (s + "_y.npy"),y)
   np.save(dst / (s + "_y_bg.npy"),d)
  np.savez(folder / "scaler.npz",mean=scaler.mean_,scale=scaler.scale_)
  (folder / "metadata.json").write_text(json.dumps(dict(protocol=protocol,feature_names=FEATURES,num_features=37,num_classes=7,num_bg_classes=4,seq_len=10,stride=1,holdout_domain=None if holdout is None else DOMAINS[holdout],split_counts={k: len(v[1]) for k,v in arrays.items()}),indent=2),encoding="utf-8")
