"""Frame profile views computed within the current ten bins only."""
import numpy as np

KEYS = ("sizes", "retry_sizes", "transitions", "legacy_rates", "tails", "radio_diff",
        "ctrl_diff", "signal_errors")


def local(kpi, c):
    return frame_views(kpi.shape[:2], c)


def frame_views(shape, c):
    if c is None:
        raise ValueError("Frame aggregates required")
    def hist(key, n):
        h = np.stack([c[f"dist_{key}_{j}"] for j in range(n)], 2)
        if h.shape[:2] != shape or not np.isfinite(h).all() or (h < 0).any():
            raise ValueError("Invalid histogram")
        return h.sum(1)
    def norm(x):
        return x / x.sum(1, keepdims=True).clip(1)
    def ratio(a, b):
        return a / (b + 2)
    def stack(*args):
        return np.column_stack(args).astype(np.float32)
    size = {k:hist("size_"+k, 19) for k in ("lost","tx","retry","ok","ht")}
    phy = {k:hist("phy_"+k, 12) for k in ("ok","err","retry","data","beacon")}
    tr = hist("transition", 49).reshape(-1, 7, 7)
    out = dict(sizes=stack(*(np.sqrt(norm(size[k])) for k in ("lost","tx","ok","ht"))),
               retry_sizes=stack(np.sqrt(norm(size["retry"])), ratio(size["retry"],size["tx"]),
                                 ratio(size["lost"],size["lost"]+size["ok"])),
               transitions=stack(np.sqrt(tr/(tr.sum(2,keepdims=True)+2)).reshape(len(tr),-1),
                                 np.sqrt(tr/(tr.sum(1,keepdims=True)+2)).reshape(len(tr),-1)),
               legacy_rates=stack(*(np.sqrt(norm(v)) for v in phy.values()),
                                  ratio(phy["err"],phy["ok"]+phy["err"]),ratio(phy["retry"],phy["data"])))
    db = {k:hist("db_"+k,26) for k in ("ok","err","legacy","legacyerr","ht","hterr",
                                       "tx","retry","ctrl","ack","cts","ba","beacon")}
    ps = {k:norm(v) for k,v in db.items()}
    def quantile(p):
        cdf = p.cumsum(1)
        return stack(*[(cdf < q).sum(1) for q in (.02,.10,.25,.5,.75,.9,.98)])
    q = {k:quantile(p) for k,p in ps.items()}
    def contrast(a,b):
        valid = (db[a].sum(1)>0)&(db[b].sum(1)>0)
        # Difference distribution is invariant to a common bin shift (away from edges).
        z = np.column_stack([(ps[a][:,max(0,k):26+min(k,0)] *
                              ps[b][:,max(0,-k):26-max(k,0)]).sum(1) for k in range(-20,21)])
        return stack((q[a]-q[b])*valid[:,None], np.sqrt(z))
    out["tails"] = stack(*[(v-v[:,3:4]) for v in q.values()])
    out["radio_diff"] = stack(*(contrast(a,b) for a,b in
                               (("tx","err"),("beacon","err"),("ht","legacy"),("retry","tx"))))
    out["ctrl_diff"] = stack(*(contrast(a,b) for a,b in
                              (("cts","ba"),("ack","ba"),("ctrl","tx"),("ctrl","err"))))
    out["signal_errors"] = stack(*(ratio(db[a],db[a]+db[b]) for a,b in
                                   (("err","ok"),("legacyerr","legacy"),("hterr","ht"))),
                                  ratio(db["retry"],db["tx"]))
    return out
