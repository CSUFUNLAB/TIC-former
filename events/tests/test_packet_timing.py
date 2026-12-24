import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from packet_timing import adjacent_us, clock_timing, frame_timing
from prepare_events import extract_recording


class PacketTiming(unittest.TestCase):
    def test_host_gaps(self):
        ts = np.array([0, 16, 33, 32, 200000, 204097])
        bins = np.array([0, 0, 0, 0, 1, 1])
        bad = np.array([False, True, False, False, False, True])
        h, _, valid = frame_timing(ts, bins, np.arange(2), bad)
        np.testing.assert_array_equal(valid, [False, True, True, False, False, True])
        np.testing.assert_array_equal(h["phy_gap_error_0"], [1, 0])
        np.testing.assert_array_equal(h["phy_gap_success_1"], [1, 0])
        np.testing.assert_array_equal(h["phy_gap_rx_9"], [0, 1])
        self.assertEqual(len(h), 30)

    def test_hardware_wrap_reset_and_boundary(self):
        gaps, valid = adjacent_us([2**32 - 16, 0, 0, 200000, 5, 6],
                                  [0, 0, 0, 0, 0, 1], hardware=True)
        self.assertEqual(gaps[1], 16)
        np.testing.assert_array_equal(valid, [False, True, True, False, False, False])

    def test_response_does_not_cross_bins(self):
        data = np.array([True, False, True, False])
        no = np.zeros(4, dtype=bool)
        h, _, _ = clock_timing([0, 48, 80, 128], np.array([0, 0, 0, 1]),
                                np.arange(2), no, no, ~data, data, no)
        np.testing.assert_array_equal(h["clock_reply_3"], [1, 0])
        self.assertEqual(len(h), 112)

    def test_offline_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for version in (9, 15, 16):
                (root / f"capture{version}").mkdir()
            csv, pcap = root / "example.csv", root / "exp_example.pcap"
            # Minimal classic PCAP with the Round1 legacy radiotap layout.
            with pcap.open("wb") as f:
                f.write(struct.pack("<IHHIIII", 0xa1b2c3d4, 2, 4, 0, 0, 65535, 127))
                for i in range(12):
                    for offset, subtype in ((100, 8), (132, 212)):
                        # Keep frames inside the bin, not on floating-point bin edges.
                        us = 200000 * i + offset + (1000 if i else 0)
                        buf = bytearray(38)
                        struct.pack_into("<HHII", buf, 0, 0, 36, 0xa000402f, 0x820)
                        struct.pack_into("<Q", buf, 16, us)
                        buf[30], buf[34], buf[36] = 196, 196, subtype
                        f.write(struct.pack("<IIII", 100 + us // 1000000, us % 1000000, 38, 38))
                        f.write(buf)
            rel = np.arange(1, 12) * .2
            frame = pd.DataFrame(dict(timestamp=100.0001 + rel, rel_time=rel,
                                      global_pkt_count=2, global_rssi_mean=-60))
            frame.to_csv(csv, index=False)
            self.assertEqual(extract_recording(csv, pcap, root), 1.)
            for version, width, key in [(9, 233, "phy_gap_rx_1"), (15, 188, "clock_reply_2"),
                                        (16, 542, "dist_transition_38")]:
                with np.load(root / f"capture{version}/example.npz") as z:
                    self.assertEqual(z["values"].shape, (11, width))
                    np.testing.assert_array_equal(z["values"][:, z["columns"].tolist().index(key)], 1)
            frame["global_pkt_count"] = 3
            frame.to_csv(csv, index=False)
            with self.assertRaisesRegex(ValueError, "packet counts"):
                extract_recording(csv, pcap, root)
