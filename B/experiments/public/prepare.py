"""Rebuild JamShield RAW37 partitions for protocols A,B1,and B2 from the 20 CSVs."""
import argparse,csv,glob,hashlib,os,re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED,SEQ_LEN,STRIDE,TEST_RATIO,VAL_RATIO = 42,10,5,0.3,0.2
RAW37 = [
 "tx_total_pkts","tx_total_bytes","tx_ucast_pkts","tx_ucast_bytes",
 "tx_mcast_bcast_pkts","tx_mcast_bcast_bytes","tx_failures",
 "rx_data_pkts","rx_data_bytes","rx_ucast_pkts","rx_ucast_bytes",
 "rx_mcast_bcast_pkts","rx_mcast_bcast_bytes","rx_decrypt_succeeds",
 "tx_data_pkts_retried","tx_total_pkts_sent","tx_pkts_retries",
 "tx_pkts_retry_exhausted","rx_total_pkts_retried",
 "rate_last_tx_pkt_min","rate_last_tx_pkt_max",
 *[f"per_antenna_rssi_last_rx_data_frame_{i}" for i in range(1,5)],
 *[f"per_antenna_avg_rssi_rx_data_frames_{i}" for i in range(1,5)],
 *[f"per_antenna_noise_floor_{i}" for i in range(1,5)],
 *[f"sinr_per_antenna_{i}" for i in range(1,5)],
]

def _clean(p): return "benign" in os.path.basename(p).lower()
def _fam(p):
 n = os.path.basename(p).lower()
 return "benign" if _clean(p) else next((k for k in ("constant","random","reactive") if k in n),"unknown")
def _scen(p):
 n = os.path.basename(p).lower()
 if _clean(p): return "benign"
 m = re.search(r"(\d+db)",n)
 return m.group(1) if m else next((k for k in ("additional_end_devices","dynamic_gain","nlos","los") if k in n),"unknown")

def _fill(df):
 for c in df.columns:
  if c not in ("sample","station","attack"):
   df[c] = pd.to_numeric(df[c],errors="coerce")
 num = df.select_dtypes(include=[np.number]).columns
 df[num] = df[num].replace([np.inf,-np.inf],np.nan)
 df[num] = df[num].fillna(df[num].median(numeric_only=True).fillna(0.0)).fillna(0.0)
 return df

def _wins(x,y,z,maj=False):
 if len(x) < SEQ_LEN:
  return np.empty((0,SEQ_LEN,x.shape[-1]),np.float32),np.empty((0,),np.int64),np.empty((0,z.shape[1]),object)
 xs,ys,zs = [],[],[]
 for s in range(0,len(x) - SEQ_LEN + 1,STRIDE):
  e = s + SEQ_LEN
  xs.append(x[s:e])
  ys.append(int(np.round(np.mean(y[s:e]))) if maj else int(y[e - 1]))
  zs.append(z[e - 1])
 return np.asarray(xs,np.float32),np.asarray(ys,np.int64),np.asarray(zs,object)

def _bal(x,y,z,seed=SEED):
 i0,i1 = np.where(y == 0)[0],np.where(y == 1)[0]
 if not len(i0) or not len(i1): return x,y,z
 rng,n = np.random.default_rng(seed),min(len(i0),len(i1))
 idx = np.concatenate([rng.choice(i0,n,False),rng.choice(i1,n,False)])
 rng.shuffle(idx)
 return x[idx],y[idx],z[idx]

def _shuf(x,y,z,seed=SEED):
 if not len(x): return x,y,np.zeros(0,np.int64),z
 idx = np.arange(len(x))
 np.random.default_rng(seed).shuffle(idx)
 return x[idx],y[idx],np.zeros(len(x),np.int64),z[idx]

def _std(tr,va,te,eps=1e-6):
 m = tr.reshape(-1,tr.shape[-1]).mean(0)
 s = np.where(tr.reshape(-1,tr.shape[-1]).std(0) < eps,1.0,tr.reshape(-1,tr.shape[-1]).std(0))
 return ((tr - m) / s).astype(np.float32),(((va - m) / s).astype(np.float32) if len(va) else va.astype(np.float32)),((te - m) / s).astype(np.float32)

def _save(d,p,x,y,yb,z):
 d.mkdir(parents=True,exist_ok=True)
 for k,v in [("X",x),("y",y),("y_bg",yb),("z",z.astype(str))]:
  np.save(d / f"{p}_{k}.npy",v,allow_pickle=False)

def _cat(ts):
 return tuple(np.concatenate(a,0) for a in zip(*ts)) if ts else (np.empty((0,SEQ_LEN,len(RAW37)),np.float32),np.empty((0,),np.int64),np.empty((0,4),object))

def build_public(raw_dir,out_dir,protocol):
 files = sorted(glob.glob(str(raw_dir / "*.csv")))
 trips,clean_t,jam_by = [],[],{}
 for fp in files:
  df = _fill(pd.read_csv(fp))
  fam,sc,fn = _fam(fp),_scen(fp),os.path.basename(fp)
  lbl = 0 if _clean(fp) else 1
  y_col = np.clip(pd.to_numeric(df["attack"],errors="coerce").fillna(0).astype(np.int64).values,0,1) if (protocol == "A" and "attack" in df) else np.full(len(df),lbl,np.int64)
  st_col = df["station"].astype(str).values if "station" in df else np.full(len(df),"all")
  for st in pd.unique(st_col):
   m = st_col == st
   sub = df.loc[m].reset_index(drop=True)
   for c in RAW37:
    if c not in sub: sub[c] = 0.0
   z = np.column_stack([np.full(len(sub),fn,object),np.full(len(sub),str(st),object),np.full(len(sub),fam,object),np.full(len(sub),sc,object)])
   xs,ys,zs = _wins(sub[RAW37].to_numpy(np.float32),y_col[m],z,maj=(protocol == "A"))
   if len(xs):
    if protocol == "A": trips.append((xs,ys,zs))
    else: (clean_t if lbl == 0 else jam_by.setdefault(sc if protocol == "B1" else fam,[])).append((xs,ys,zs))
 if protocol == "A":
  xa,ya,za = _cat(trips)
  tr,te = train_test_split(np.arange(len(xa)),test_size=TEST_RATIO,random_state=SEED,stratify=ya if len(np.unique(ya)) > 1 else None)
  x_tr,y_tr,z_tr = _bal(xa[tr],ya[tr],za[tr],SEED)
  tr2,va2 = train_test_split(np.arange(len(y_tr)),test_size=0.2,random_state=SEED,stratify=y_tr)
  x_tr,x_va,x_te = _std(x_tr[tr2],x_tr[va2],xa[te])
  _save(out_dir / "train_data","train",*_shuf(x_tr,y_tr[tr2],z_tr[tr2],SEED))
  _save(out_dir / "val_data","val",x_va,y_tr[va2],np.zeros(len(va2),np.int64),z_tr[va2])
  _save(out_dir / "test_data","test",*_shuf(x_te,ya[te],za[te],SEED))
  return
 xc,yc,zc = _cat(clean_t)
 for fi,hold in enumerate(sorted(k for k in jam_by if k not in ("unknown","benign"))):
  fs = SEED + fi * 97
  x_jt,y_jt,z_jt = _cat(jam_by[hold])
  x_jr,y_jr,z_jr = _cat([t for k,v in jam_by.items() if k not in (hold,"unknown") for t in v])
  idx = np.arange(len(xc)); np.random.default_rng(fs).shuffle(idx)
  nt = max(1,min(len(xc) - 1,int(round(len(xc) * TEST_RATIO))))
  x_tv,y_tv,z_tv = np.concatenate([xc[idx[nt:]],x_jr],0),np.concatenate([yc[idx[nt:]],y_jr],0),np.concatenate([zc[idx[nt:]],z_jr],0)
  tr_i,va_i = train_test_split(np.arange(len(x_tv)),test_size=VAL_RATIO,random_state=fs,stratify=y_tv if len(np.unique(y_tv)) > 1 else None)
  x_tr,y_tr,z_tr = _bal(x_tv[tr_i],y_tv[tr_i],z_tv[tr_i],fs)
  x_te,y_te,z_te = np.concatenate([xc[idx[:nt]],x_jt],0),np.concatenate([yc[idx[:nt]],y_jt],0),np.concatenate([zc[idx[:nt]],z_jt],0)
  x_tr,x_va,x_te = _std(x_tr,x_tv[va_i],x_te)
  fd = out_dir / f"fold_{re.sub(r'[^a-zA-Z0-9_.-]+','_',hold)}"
  _save(fd / "train_data","train",*_shuf(x_tr,y_tr,z_tr,fs))
  _save(fd / "val_data","val",*_shuf(x_va,y_tv[va_i],z_tv[va_i],fs))
  _save(fd / "test_data","test",*_shuf(x_te,y_te,z_te,fs))

def main():
 p = argparse.ArgumentParser(description=__doc__)
 p.add_argument("--raw",type=Path,required=True)
 p.add_argument("--out",type=Path,default=Path("local_data"))
 p.add_argument("--protocol",choices=("A","B1","B2"),nargs="+",default=["A","B1","B2"])
 a = p.parse_args()
 exp = {r["filename"]: r["sha256"] for r in csv.DictReader(Path(__file__).with_name("manifest.csv").open(encoding="utf-8-sig"))}
 if len(exp) != 20 or set(exp) != {f.name for f in a.raw.glob("*.csv")}:
  p.error("Supply exactly the 20 CSV files in manifest.csv")
 for n,h in exp.items():
  if hashlib.sha256((a.raw / n).read_bytes()).hexdigest() != h: raise ValueError("Different CSV: " + n)
 if len(set(a.protocol)) != len(a.protocol) or any((a.out / v).exists() for v in a.protocol):
  p.error("Choose new output folders")
 for proto in a.protocol:
  build_public(a.raw.resolve(),a.out / proto,proto)
  print("Prepared",proto,flush=True)

if __name__ == "__main__":
 main()
