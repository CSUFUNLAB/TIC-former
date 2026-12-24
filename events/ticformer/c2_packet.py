"""Local ten-bin statistics. No class, timestamp, session or load identifier is a predictor."""
import numpy as np


def pool(count, mean, std):
    """Reconstruct pooled packet moments from bin counts and sample SD."""
    n = count.sum(1)
    mu = (count * mean).sum(1) / n.clip(1)
    within = ((count-1).clip(0) * std**2).sum(1)
    between = (count * (mean-mu[:, None])**2).sum(1)
    sd = np.sqrt((within+between)/(n-1).clip(1))
    return mu, sd, np.sqrt(within/n.clip(1)), np.sqrt(between/n.clip(1))


def window_views(kpi, capture=None):
    if kpi.ndim != 3 or kpi.shape[1:] != (10, 24) or not np.isfinite(kpi).all():
        raise ValueError("Expected finite raw (N,10,24) KPI windows")
    def stack(*groups):
        return np.column_stack(groups).astype(np.float32)
    def stats(v):
        return stack(v.mean(1), v.std(1), np.abs(np.diff(v, axis=1)).mean(1))
    x = kpi.transpose(2, 0, 1)
    n, total = x[15], x[18]
    radio, iat, rate, retry, nav = [pool(n, x[j], x[j+1]) for j in (1, 3, 7, 11, 13)]
    target = stack(*rate, *retry, *nav, radio[1], radio[2], radio[3],
                   iat[1]/(iat[0]+1e-5), iat[2]/(iat[0]+1e-5),
                   (x[13]>0).sum(1)/(n>0).sum(1).clip(1),
                   (x[8]>0).sum(1)/(n>1).sum(1).clip(1))
    relative = stack(target, stats(n / total.clip(1)), stats(x[3]*n),
                     stats(x[4]*n), stats(x[20]/total.clip(1)), stats(x[20]*n),
                     stats(x[13]/(1+x[16])), stats(x[17]/(1+x[16])),
                     stats(x[9]), stats(x[23]), stats(x[8]/(1+x[7])),
                     stats(x[11]*n), stats(x[14]/(1+x[13])))
    # Exclude the legacy global RSSI mean, whose missing-frame fraction depends on load.
    views = dict(target=target, relative=relative, level=stack(relative, *radio, stats(x[6])))
    if capture is not None:
        if any(v.shape != n.shape for v in capture.values()):
            raise ValueError("Misaligned capture features")
        support = np.rint(total * capture["coverage"])
        valid = pool(support, capture["valid_rssi"], capture["valid_sd"])
        corrected = stack(relative, *valid, *radio, radio[0]-valid[0])
        parts = []
        for key in ("ack", "cts", "blockack", "qos", "beacon", "data"):
            counts = capture[key+"_n"]
            m = pool(counts, capture[key+"_rssi"], capture[key+"_sd"])
            delta = np.where(counts.sum(1)>0, m[0]-valid[0], 0.)
            parts.append(stack(delta, m[1], m[2], m[3], stats(counts/support.clip(1)),
                               stats(capture[key+"_retry"])))
        views.update(corrected=corrected, frame_mix=stack(target, *parts),
                     combined=stack(corrected, *parts))
        if "good_valid" in capture:
            c = capture
            def ratio(numerator, denominator):
                num, den = c[numerator], c[denominator]
                return stack(num.sum(1)/den.sum(1).clip(1), stats(num/den.clip(1)))
            power = {key:pool(c[key+"_valid"], c[key+"_dbm"], c[key+"_spread"])
                     for key in ("good", "bad", "legacy", "ht", "ctrl", "tx")}
            quality = stack(ratio("legacy_error","legacy_total"), ratio("ht_error","ht_total"),
                            ratio("no_signal_error","no_signal_total"), ratio("data_retry_count","data_total"),
                            ratio("weak_bad","weak_total"), ratio("weak_good","good_valid"),
                            stats(c["bad_share"]), *(power[k][1] for k in power))
            control = stack(ratio("qos","ba"), ratio("rts","cts"), ratio("cts","ba"),
                            ratio("short_ctrl","long_ctrl"), ratio("legacy_data","beacons"),
                            ratio("qos","cts"), ratio("ba","data_total"), ratio("rts","beacons"))
            contrasts = []
            for u,v in [("ctrl","tx"),("good","bad"),("legacy","ht")]:
                known = (c[u+"_valid"].sum(1)>0) & (c[v+"_valid"].sum(1)>0)
                contrasts.append(np.where(known, power[u][0]-power[v][0],0))
            views.update(link=stack(control, quality, *contrasts),
                         quality=stack(target, quality, *contrasts),
                         extended=stack(corrected, *parts, quality, control, *contrasts))
    if capture is not None and "phy_gap_rx_0" in capture:
        from ticformer.c2_histograms import summarize
        views.update(summarize(capture))
    return views


def make_windows(x):
    return np.lib.stride_tricks.sliding_window_view(x, 10, axis=0).transpose(0, 2, 1)


def segments(length):
    split = int(.8*length)
    return dict(train=slice(0, split-9), val=slice(split, length-9), test=slice(None))
