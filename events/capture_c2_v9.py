"""C2 V9 radio diagnostics: no addresses, absolute clocks, packet IDs or payloads."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from audit_c2_raw import packet_rows


def physical(b,pos,rtlen,ts,bins,index,legacy,ht,signal,missing,subtype,bad,retry,length):
    def cnt(mask):
        return np.bincount(bins,weights=mask,minlength=index.max()+1)[index].astype(float)
    # Relative inter-frame times only within the same 200 ms bin.
    delta = np.diff(ts, prepend=ts[0])
    paired = np.r_[False, np.diff(bins)==0] & (delta>=0)
    out={}
    def histogram(key,mask,code,n):
        # Each output bin is a sufficient count, not a reported feature by itself.
        hist = np.bincount(bins[mask]*n+code[mask],minlength=(int(bins.max())+1)*n)
        hist = hist.reshape(-1,n)[index]
        for k in range(n):
            out[key+"_"+str(k)]=hist[:,k]
    for key,mask in [("rx",paired),("error",paired & bad),("success",paired & ~bad)]:
        histogram("phy_gap_"+key,mask,np.searchsorted([16,32,64,128,256,512,1024,2048,4096],delta),10)
    # MCS index of 39-byte and 29-byte HT layouts in the archived monitor captures.
    mcs_ok = ht | ((rtlen==29)&missing)
    mcs = b[pos+np.where(ht,36,28)].astype(int)
    mcs_ok &= ((b[pos+np.where(ht,34,26)] & 2)!=0) & (mcs<32)
    rate = b[pos+25].astype(int)
    size = length-rtlen
    data = (subtype & 12)==8
    for key,mask in [("short",data & (size<=250)),("large",data & (size>250)),
                     ("retry",data & retry),("bad",bad)]:
        good = bad if key=="bad" else ~bad
        histogram("phy_mcs_"+key,mask & mcs_ok & good,mcs%8,8)
    for key,mask in [("ctrl",(subtype&12)==4),("data",data),("bad",bad)]:
        histogram("phy_rate_"+key, legacy & mask & (bad if key=="bad" else ~bad),
                  np.searchsorted([2,4,11,12,22,24,48,72,96],rate),10)
    # Distribution of reported dBm, separating errors and successfully decoded frames.
    level = np.searchsorted([-90,-85,-80,-75,-70,-65,-60,-55,-50,-45,-40,-35,-30], signal)
    for key,mask in [("bad",bad),("ctrl",~bad & ((subtype&12)==4)),
                     ("tx",~bad & data),("beacon",~bad & (subtype==128))]:
        histogram("phy_level_"+key,mask & ~missing,level,14)
    # Compare signal changes; do not use sequence numbers or device identifiers.
    diff = np.abs(np.diff(signal, prepend=signal[0]))
    valid = paired & ~missing & np.r_[False,~missing[:-1]]
    for key,mask in [("response",delta<=256),("idle",delta>256)]:
        histogram("phy_change_"+key,valid & mask,np.searchsorted([0,1,2,4,8,16,32],diff),8)
    return out


def prepare(csv,pcap):
    frame = pd.read_csv(csv,usecols=["timestamp","rel_time","global_pkt_count","global_rssi_mean"])
    table, diag=packet_rows(pcap,frame,physical)
    if diag["count_match"]<.99:
        raise ValueError("Check PCAP/CSV alignment")
    return table


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--captures",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("local_data/capture9"))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    manifest=pd.read_csv(Path(__file__).parent/"docs/data_manifest.csv")
    for r in manifest.query("dataset=='self_collected'").itertuples():
        csv=a.data/r.filename
        if hashlib.sha256(csv.read_bytes()).hexdigest()!=r.sha256:
            raise ValueError("Input hash mismatch")
        name=r.filename[4:-len("_merged_kpi.csv")]
        table=prepare(csv,a.captures/("exp_"+name+".pcap"))
        np.savez_compressed(a.out/(name+".npz"),values=table.values.astype("float32"),
                            columns=np.asarray(table.columns,dtype=str))
        print(name,flush=True)


if __name__=="__main__":
    main()
