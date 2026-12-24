import unittest
import numpy as np
from tic_former_c1_c2_prepare import cut,fold_plan
from tic_former_c2_prepare_time import half_indices


class Partitions(unittest.TestCase):
    def test_source_split_reject_test(self):
        from source_event_split import read
        with self.assertRaises(ValueError):
            read(None, "C1", 1, "test")

    def test_history_resets_and_is_causal(self):
        from source_event_split import sequence
        x = np.arange(340, dtype="f4")[:, None]
        z = sequence(x, [170, 170])
        np.testing.assert_array_equal(z[170], 170)
        np.testing.assert_array_equal(z[169, :, 0], 162-15*np.arange(9, -1, -1))
        x[181:] = -1
        np.testing.assert_array_equal(z[:181], sequence(x, [170, 170])[:181])

    def test_distillation_isolation(self):
        from source_event_split import fit_student
        rng = np.random.default_rng(43)
        h, z = rng.normal(size=(70, 10)), rng.normal(size=(70, 7))
        y = np.arange(70)%7
        d = np.arange(70)//35
        w, b = fit_student(h, z, y, d)
        w2, b2 = fit_student(h, z*2, y, d)
        np.testing.assert_allclose(w2[:, 0], w[:, 0])
        np.testing.assert_allclose(b2[0], b[0])
        np.testing.assert_allclose(w2[:, 1], w[:, 1]*2)
        np.testing.assert_allclose(b2[1], b[1]*2)

    def test_time_splits(self):
        for n in [1450,1451,1478,1481]:
            indices=np.arange(n)
            segments=[indices[cut(n,"C1",s)] for s in ("train","val","test")]
            self.assertEqual(segments[0][0],0)
            self.assertEqual(segments[-1][-1],n-1)
            for a,b in zip(segments,segments[1:]):
                self.assertEqual(a[-1]+10,b[0])
            np.testing.assert_array_equal(indices[cut(n,"C2","train")],
                                          np.arange(int(.8*(n+9))-9))
            np.testing.assert_array_equal(indices[cut(n,"C2","val")],segments[-1])

    def test_oof(self):
        for held in range(4):
            domains=sorted(set(range(4))-{held})
            for part in ("train","val"):
                plan=fold_plan("C2",part,domains)
                self.assertEqual(sorted(j for _,j in plan),domains)
                for src,j in plan:
                    self.assertEqual(set(src),set(domains)-{j})
            self.assertEqual(fold_plan("C2","test",domains),[(tuple(domains),None)])

    def test_no_overlap_in_time_control(self):
        sizes=[151,147,148]
        offsets=np.cumsum([0]+sizes)
        seen=np.zeros(sum(sizes),int)
        for first in (True,False):
            fit,valid,n=half_indices(sizes,first)
            seen[valid]+=1
            self.assertEqual(sum(n),len(valid))
            for a,b in zip(offsets,offsets[1:]):
                src=fit[(fit>=a)&(fit<b)]
                dst=valid[(valid>=a)&(valid<b)]
                self.assertEqual(np.abs(src[:,None]-dst).min(),10)
        np.testing.assert_array_equal(seen,1)
