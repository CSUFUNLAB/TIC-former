"""Relative frame timing for the 200 ms Round1 KPI bins (microseconds)."""
import numpy as np

GAP_EDGES = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
CLOCK_EDGES = (0, 16, 32, 48, 64, 80, 96, 128, 192, 256, 512, 1024, 4096)


def adjacent_us(timestamps, bins, *, hardware=False):
    """Keep capture order. Never join distinct bins or emit absolute clocks."""
    times = np.asarray(timestamps, dtype=np.int64)
    bins = np.asarray(bins)
    if times.ndim != 1 or not times.size or times.shape != bins.shape:
        raise ValueError("Expected one timestamp per frame in a nonempty capture")
    gaps = np.diff(times, prepend=times[0])
    same_bin = np.r_[False, bins[1:] == bins[:-1]]
    if hardware:
        # Radiotap TSFT low word wraps; reject resets and gaps >= one KPI bin.
        gaps %= 2**32
        return gaps, same_bin & (gaps < 200_000)
    return gaps, same_bin & (gaps >= 0)


def interval_histograms(bins, index, gaps, valid, groups, edges):
    """One row per retained KPI bin. Each edge belongs to the lower bucket."""
    width = len(edges) + 1
    rows = int(bins.max()) + 1
    out = {}
    for name, mask in groups.items():
        keep = valid & mask
        codes = np.searchsorted(edges, gaps[keep], side="left")
        flat = np.bincount(bins[keep] * width + codes, minlength=rows * width)
        counts = flat.reshape(rows, width)[index]
        for j in range(width):
            out[f"{name}_{j}"] = counts[:, j]
    return out


def frame_timing(ts, bins, index, bad):
    gaps, valid = adjacent_us(ts, bins)
    groups = {"phy_gap_rx": True, "phy_gap_error": bad, "phy_gap_success": ~bad}
    return interval_histograms(bins, index, gaps, valid, groups, GAP_EDGES), gaps, valid


def clock_timing(clock, bins, index, bad, missing, ctrl, data, retry):
    gaps, valid = adjacent_us(clock, bins, hardware=True)
    groups = {
        "clock_all": True, "clock_bad": bad, "clock_post": np.r_[False, bad[:-1]],
        "clock_miss": missing, "clock_ctrl": ~bad & ctrl, "clock_data": ~bad & data,
        "clock_retry": ~bad & data & retry,
        "clock_reply": ~bad & ctrl & np.r_[False, (data & ~bad)[:-1]],
    }
    return interval_histograms(bins, index, gaps, valid, groups, CLOCK_EDGES), gaps, valid
