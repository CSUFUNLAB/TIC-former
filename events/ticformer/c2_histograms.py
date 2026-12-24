"""Reduce ten local bin counts to rate and signal distributions."""
import numpy as np


def summarize(capture):
    spec = {"timing": [("gap_"+name, 10) for name in ("rx","success","error")],
            "mcs": [("mcs_"+name, 8) for name in ("short","large","retry","bad")],
            "rate": [("rate_"+name, 10) for name in ("ctrl","data","bad")],
            "rssi": [("level_"+name, 14) for name in ("bad","ctrl","tx","beacon")],
            "change": [("change_"+name,8) for name in ("response","idle")]}
    out={}
    for name,groups in spec.items():
        parts=[]
        for key,n in groups:
            hist=np.stack([capture[f"phy_{key}_{i}"] for i in range(n)],axis=-1)
            if (hist<0).any() or not np.isfinite(hist).all():
                raise ValueError("Invalid histogram")
            counts=hist.sum(axis=1)
            share=counts/counts.sum(1,keepdims=True).clip(1)
            row_share=hist/hist.sum(2,keepdims=True).clip(1)
            parts.extend([np.sqrt(share),np.sqrt(row_share).std(1)])
        out[name]=np.column_stack(parts).astype("float32")
    return out
