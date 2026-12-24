import unittest

import numpy as np

from tic_former_c2_gate import calibrate, combined, confirm, debounce


class Alarms(unittest.TestCase):
    def test_rearm(self):
        seq = np.array([0., -1.] + [1.]*10 + [-1.]*3)
        expected = [True]+[False]*10+[True]+[False]*3
        np.testing.assert_array_equal(confirm(seq, [15]), expected)
        np.testing.assert_array_equal(debounce(seq, [15]), [True]*14+[False])
        seq[:2] = -1
        np.testing.assert_array_equal(debounce(seq, [15]), [False]*11+[True]*3+[False])

    def test_streams(self):
        g = np.random.default_rng(3).normal(size=(3, 410))
        g[:, 207:286] += 3
        for hold in (False, True):
            for scale in (0., 1.):
                full = combined(g, [207,203], scale, hold)
                np.testing.assert_array_equal(full[207:], combined(g[:,207:], [203], scale, hold))
                np.testing.assert_array_equal(full[:324], combined(g[:,:324], [207,117], scale, hold))
                if not hold:
                    self.assertFalse((full & (g.mean(0)<0)).any())

    def test_constraints(self):
        y = np.tile([0,1], 9)
        d = np.repeat([0,1,3], 6)
        gap = np.tile([.01,.02], (3,9))
        gap[0] += 1.
        gap[2] -= 1.
        scale, trials = calibrate(gap, [6,6,6], y, d)
        self.assertEqual(scale, 0.)
        self.assertTrue(all(not trial["eligible"] for trial in trials[1:]))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            confirm(np.ones(12), [9])
        with self.assertRaises(ValueError):
            combined(np.full((3,12), np.nan), [12], 0.)
        with self.assertRaises(ValueError):
            combined(np.ones((3,12)), [12], -1.)
