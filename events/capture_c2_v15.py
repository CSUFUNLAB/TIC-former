"""Extra per-bin radiotap summaries for the existing round-1 captures only."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from audit_c2_raw import packet_rows


def extra(b,pos,rtlen,ts,bins,index,legacy,ht,signal,missing,subtype,bad,retry,length):
    # The second present bitmap is 0x820: dBm signal and antenna index.
    ext=legacy|ht
    if not np.all(b[pos[ext]+8]==32) or not np.all(b[pos[ext]+9]==8):
        raise ValueError("Unexpected extended bitmap")
    second=np.zeros(len(pos),float)
    second[ext]=b[pos[ext]+rtlen[ext]-2].view("int8")
    valid=ext&~missing
    delta=signal-second
    out={}
    def hist(name,mask,values,edges):
        k=len(edges)+1
        codes=np.searchsorted(edges,values[mask])
        h=np.bincount(bins[mask]*k+codes,minlength=(bins.max()+1)*k).reshape(-1,k)[index]
        for j in range(k):
            out[name+"_"+str(j)]=h[:,j]
    data=(subtype&12)==8
    ctrl=(subtype&12)==4
    for key,mask in [("data",data&~bad),("ctrl",ctrl&~bad),("beacon",(subtype==128)&~bad),
                     ("ht",ht&~bad),("bad",bad),("retry",data&retry&~bad)]:
        hist("dual_"+key,valid&mask,delta,[-2,-1,0,1,2,3,5,8,12])
    # Use low 32 bits modulo 2**32 for adjacent differences only.
    base=pos+np.where(ext,16,8)
    clock=sum(b[base+j].astype("int64")<<(8*j) for j in range(4))
    dt=np.diff(clock,prepend=clock[0])%(2**32)
    pair=np.r_[False,np.diff(bins)==0]&(dt<200000)
    prev=lambda x:np.r_[False,x[:-1]]
    for key,mask in [("all",pair),("bad",bad),("post",prev(bad)),("miss",missing),
                     ("ctrl",~bad&ctrl),("data",~bad&data),("retry",~bad&data&retry),
                     ("reply",~bad&ctrl&prev(data&~bad))]:
        hist("clock_"+key,pair&mask,dt,[0,16,32,48,64,80,96,128,192,256,512,1024,4096])
    diff=np.abs(np.diff(delta,prepend=delta[0]))
    both=valid&prev(valid)&pair
    for key,mask in [("fast",dt<=256),("slow",dt>256)]:
        hist("swing_"+key,both&mask,diff,[0,1,2,3,5,8,12])
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--captures",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("local_data/capture15"))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    manifest=pd.read_csv(Path(__file__).parent/"docs/data_manifest.csv")
    for r in manifest.query("dataset=='self_collected'").itertuples():
        csv=a.data/r.filename
        if hashlib.sha256(csv.read_bytes()).hexdigest()!=r.sha256:
            raise ValueError("Input hash mismatch")
        name=r.filename[4:-len("_merged_kpi.csv")]
        df=pd.read_csv(csv,usecols=["timestamp","rel_time","global_pkt_count","global_rssi_mean"])
        table,diag=packet_rows(a.captures/("exp_"+name+".pcap"),df,extra)
        if diag["count_match"]<.99:
            raise ValueError("Unaligned capture")
        table=table.filter(regex="^(dual|clock|swing)_")
        np.savez_compressed(a.out/(name+".npz"),values=table.to_numpy(np.float32),
                            columns=np.asarray(table.columns,dtype=str))
        print(name,diag["count_match"],flush=True)


if __name__=="__main__":
    main()
