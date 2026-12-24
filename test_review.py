import json
import unittest

import numpy as np
import torch

from run import FOLDS, LOADS, ORDER_PUBLIC, ORDER_SELF, prepare, split_ranges
from run import (
    GRL,
    MCDA,
    TIC_Former,
    direction_mask,
    supervised_contrast,
)
from run import CONFIG, ROOT, SEEDS, encode_domains, settings, source_domains, seed_all
from run import DomainBalancedSampler, f1, measure, summary


class ReviewTests(unittest.TestCase):
    def test_balanced_batches(self):
        d = np.repeat(np.arange(3), [70, 35, 91])
        y = np.arange(len(d)) % 7
        def plan(seed):
            return list(DomainBalancedSampler(y, d, 64, seed_all(seed)))
        self.assertEqual(plan(42), plan(42))
        self.assertNotEqual(plan(42), plan(43))
        for batch in plan(42):
            self.assertEqual(len(batch), 64)
            self.assertEqual(sorted(np.bincount(d[batch])), [21, 21, 22])
            self.assertEqual(len(set(zip(y[batch], d[batch]))), 21)
        proxy = np.repeat([-1, 0, 1], [30, 3, 87])
        for b in DomainBalancedSampler((proxy >= 0).astype(int), proxy, 32, seed_all(42)):
            self.assertEqual(np.bincount(proxy[b]+1).tolist(), [8, 12, 12])
        with self.assertRaises(ValueError):
            DomainBalancedSampler(y, d*0, 64, seed_all(42))

    def test_fixed_mcda(self):
        # Q=K=0, V=I, sigma=ln(2)+epsilon. Two time steps, one head.
        block = MCDA(2, 1, 1.0).double()
        with torch.no_grad():
            for param in block.parameters():
                param.zero_()
            block.attention.proj.weight[4:] = torch.eye(2)
        output, kl = block(torch.eye(2, dtype=torch.float64)[None])
        q = 0.26101899976638915
        ref = torch.tensor([[[1-q, q], [q, 1-q]]], dtype=torch.float64)
        torch.testing.assert_close(output, ref, rtol=0, atol=1e-10)
        self.assertAlmostEqual(kl.item(), 0.4974070246199262, places=10)

    def test_gate_and_heads(self):
        model = TIC_Former(CONFIG["C1"], ORDER_SELF, [0, 1, 2, 3]).eval()
        features = {}
        def capture(module, inputs, result):
            features["streams"] = inputs[0].chunk(2, dim=1)
        hook = model.gate.register_forward_hook(capture)
        with torch.no_grad():
            model.gate.weight.zero_()
            model.gate.bias.zero_()
            alarm, types, z, _ = model(torch.randn(3, 10, 37))
        hook.remove()
        torch.testing.assert_close(z, sum(features["streams"]) / 2)
        self.assertEqual((alarm.shape, types.shape), ((3, 2), (3, 6)))

    def test_paper_config(self):
        paper = {
            "independent_seeds": 3,
            "fixed": {"wd": 0.001, "bg": 1.0},
            "choices": {"heads": [4, 8], "layers": [2, 3]},
            "ranges": {
                "width": [128, 160],
                "ff": [256, 640],
                "dropout": [0.10, 0.15],
                "lr": [0.0001, 0.0002],
                "epochs": [60, 100],
                "con": [0.05, 0.10],
                "aux": [0.2, 1.0],
                "grl": [0.05, 0.10],
            },
        }
        self.assertEqual(len(set(SEEDS)), paper["independent_seeds"])
        for p in FOLDS:
            cfg = settings(p, False)["config"]
            for k, value in paper["fixed"].items():
                self.assertEqual(cfg[k], value)
            for k, values in paper["choices"].items():
                self.assertIn(cfg[k], values)
            for k, (low, high) in paper["ranges"].items():
                self.assertTrue(low <= cfg[k] <= high, (p, k))

    def test_binary_transfer(self):
        seed_all(42)
        for p in ("B1", "B2"):
            x = np.ones((160, 37), dtype="f4")
            groups = [("data_benign_1.csv", 0, 0, 0, x)]
            for key in FOLDS[p]:
                name = "constant_jammer_" + key if p == "B1" else key + "_jammer_los"
                groups.append((name + ".csv", 0, 1, 0, x))
            for held, fold in enumerate(FOLDS[p]):
                data, split = prepare(groups, p, fold)
                _, y, d, _ = data["train"]
                domains = source_domains(CONFIG[p], d)
                self.assertNotIn(held, domains)
                self.assertEqual(len(domains), len(FOLDS[p]) - 1)
                self.assertTrue(np.all(d[y == 0] == -1))
                for k in ("val", "test"):
                    self.assertTrue(np.all(data[k][2] == -1))
                self.assertNotIn(fold, split["proxy_train_counts"])
                self.assertEqual(set(encode_domains(domains, d)), {-1, *range(len(domains))})

            model = TIC_Former(CONFIG[p], ORDER_PUBLIC, domains).eval()
            self.assertFalse(model.has_types)
            batch = torch.randn(4, 10, 37)
            labels = torch.tensor([0, 0, 1, 1])
            ids = torch.tensor([-1, -1, 0, 1])
            loss = model.objective(batch, labels, ids)
            loss.backward()
            self.assertGreater(model.discriminators[0][-1].weight.grad.abs().sum(), 0)
            self.assertIsNone(model.type_head.weight.grad)
            rep = torch.randn(4, 16, requires_grad=True)
            supervised_contrast(rep, labels, ids, 0.07).backward()
            self.assertGreater(rep.grad[2:].abs().sum(), 0)
            self.assertTrue(torch.isfinite(model.objective(batch, labels * 0, ids * 0 - 1)))

    def test_manifest_and_schema(self):
        import json
        from pathlib import Path
        root = Path(__file__).resolve().parent
        rows = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 48)
        self.assertEqual(sum(r["dataset"] == "jamshield" for r in rows), 20)
        self.assertEqual(sum(r["dataset"] == "self_collected" for r in rows), 28)
        for r in rows:
            self.assertGreater(int(r["rows"]), 0)
            self.assertEqual(len(r["sha256"]), 64)

    def test_order_and_direction(self):
        self.assertEqual(sorted(ORDER_PUBLIC), list(range(37)))
        self.assertEqual(sorted(ORDER_SELF), list(range(1, 37)))
        self.assertNotIn(0, ORDER_SELF)
        for sz in (36, 37):
            a = direction_mask(sz).softmax(1)
            self.assertEqual(a.triu(1).count_nonzero(), 0)
            self.assertGreater(a[-1, 0], 0)

    def test_grl(self):
        x = torch.ones(2, requires_grad=True)
        GRL.apply(x, 0.1).sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, -0.1))

    def test_mcda_bias(self):
        block = MCDA(4, 1, 1.0)
        x = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
        with torch.no_grad():
            block.attention.proj.weight.zero_()
            block.attention.proj.bias.zero_()
            block.attention.proj.weight[8:] = torch.eye(4)
        biased, kl = block(x)
        block.beta = 0.0
        uniform, _ = block(x)
        torch.testing.assert_close(uniform, x.mean(1, keepdim=True).expand_as(x))
        self.assertFalse(torch.allclose(biased, uniform))
        self.assertTrue(kl > 0)

    def test_positive_pairs(self):
        z = torch.eye(4, requires_grad=True)
        y = torch.tensor([0, 0, 1, 1])
        self.assertEqual(supervised_contrast(z, y, torch.zeros_like(y), 0.07).item(), 0.0)
        loss = supervised_contrast(z, y, torch.tensor([0, 1, 0, 1]), 0.07)
        self.assertAlmostEqual(loss.item(), np.log(3), places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_split_and_scaler(self):
        groups = [(f"run{y}", 0, y, 0, np.zeros((200, 37), dtype="f4")) for y in range(7)]
        for g in groups:
            g[-1][160:] = 1000
        a, info = prepare(groups, "C1", "all")
        self.assertEqual(max(info["mean"]), 0.0)
        self.assertTrue((a["test"][0] == 1000).all())
        self.assertLess(a["train"][3][:, 1].max() + 9, a["val"][3][:, 1].min())
        self.assertLess(a["val"][3][:, 1].max() + 9, a["test"][3][:, 1].min())
        for i, fold in enumerate(LOADS):
            self.assertEqual(split_ranges("C2", fold, "x", 1, i, 200)["test"], [0, 200])
        for p in ("B1", "B2"):
            for fold in FOLDS[p]:
                name = "constant_jammer_" + fold + ".csv" if p == "B1" else fold + "_jammer_los.csv"
                self.assertEqual(split_ranges(p, fold, name, 1, 0, 200)["test"], [0, 200])

    def test_metrics(self):
        y = np.arange(7)
        scores, _ = measure("C2", y, np.zeros(7), np.maximum(y - 1, 0))
        self.assertEqual(scores["type_macro_F1"], 1.0)
        self.assertEqual(scores["alarm_F1"], 0.0)
        self.assertLess(scores["E2E_macro_F1"], 0.1)
        scores, _ = measure("B2", np.array([0, 0, 0, 1]), np.array([0.0, 0.0, 0.5, 0.5]), None)
        self.assertAlmostEqual(scores["binary_macro_F1"], (0.8 + 2 / 3) / 2)
        self.assertAlmostEqual(scores["positive_F1"], 2 / 3)
        self.assertEqual(f1(np.diag([1, 0]))[1], 0.0)
        row = summary("A", "test", "positive_F1", {"42": 0.1, "43": 0.2, "44": 0.3}, 0.22, "test")
        self.assertAlmostEqual(row["sample_sd"], 0.1)
        self.assertTrue(row["within_tolerance"])

    def test_gradients_and_repeatability(self):
        cfg = CONFIG["C2"]

        def step():
            seed_all(42)
            model = TIC_Former(cfg, ORDER_SELF, [0, 1, 2])
            x = torch.randn(14, 10, 37)
            y = torch.arange(7).repeat(2)
            d = torch.arange(14) % 3
            loss = model.objective(x, y, d)
            loss.backward()
            for param in model.parameters():
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())
            return loss.detach()

        torch.testing.assert_close(step(), step(), rtol=0, atol=0)

    def test_cli_end_to_end_and_tamper_detection(self):
        import sys
        import tempfile
        from pathlib import Path
        from unittest import mock
        import run as run_mod

        fake_groups = [
            ("data_benign_1.csv", 0, 0, 0, np.zeros((100, 37), dtype="f4")),
            ("constant_jammer_gaussian_10db.csv", 0, 1, 0, np.ones((100, 37), dtype="f4")),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "runs"
            raw_dir = Path(tmp) / "raw"
            raw_dir.mkdir()
            with mock.patch.object(run_mod, "check_environment", return_value=None), mock.patch.object(
                run_mod, "tracks", return_value=(fake_groups, {"dummy.csv": "0" * 64})
            ):
                for action in ("train", "evaluate", "verify", "create-manifest"):
                    argv = ["run.py", action, "A", "--out", str(out_dir), "--device", "cpu", "--smoke"]
                    if action in ("train", "evaluate"):
                        argv.extend(["--raw", str(raw_dir)])
                    with mock.patch.object(sys, "argv", argv):
                        run_mod.main()

            run_dir = out_dir / "smoke" / "A"
            self.assertTrue((run_dir / "scores.csv").is_file())
            self.assertTrue((run_dir / "folds.csv").is_file())
            self.assertTrue((run_dir / "artifact_manifest.sha256").is_file())
            leaf = run_dir / "42" / "all"
            self.assertTrue((leaf / "run.json").is_file())
            self.assertTrue((leaf / "train_metrics.json").is_file())
            self.assertTrue((leaf / "evaluate_metrics.json").is_file())

            # Tampering scores.csv must be detected by verify via existing artifact_manifest.sha256.
            scores_file = run_dir / "scores.csv"
            orig_scores = scores_file.read_text(encoding="utf-8")
            scores_file.write_text(orig_scores + " ", encoding="utf-8")
            with mock.patch.object(run_mod, "check_environment", return_value=None), mock.patch.object(
                sys, "argv", ["run.py", "verify", "A", "--out", str(out_dir), "--smoke"]
            ):
                with self.assertRaises(ValueError):
                    run_mod.main()
            scores_file.write_text(orig_scores, encoding="utf-8")

            # Tampering history.csv must be detected by verify.
            hist = leaf / "history.csv"
            orig_hist = hist.read_text(encoding="utf-8")
            hist.write_text(orig_hist + "\n", encoding="utf-8")
            with mock.patch.object(run_mod, "check_environment", return_value=None), mock.patch.object(
                sys, "argv", ["run.py", "verify", "A", "--out", str(out_dir), "--smoke"]
            ):
                with self.assertRaises(ValueError):
                    run_mod.main()
            hist.write_text(orig_hist, encoding="utf-8")

            # Missing predictions.npz must be detected by verify.
            (leaf / "predictions.npz").unlink()
            with mock.patch.object(run_mod, "check_environment", return_value=None), mock.patch.object(
                sys, "argv", ["run.py", "verify", "A", "--out", str(out_dir), "--smoke"]
            ):
                with self.assertRaises(FileNotFoundError):
                    run_mod.main()

    def test_parameter_count_breakdown(self):
        model = TIC_Former(CONFIG["C1"], ORDER_SELF, [0, 1, 2, 3])
        total = sum(p.numel() for p in model.parameters())
        infer_only = sum(
            p.numel() for n, p in model.named_parameters() if not n.startswith("discriminators.")
        )
        self.assertEqual(total, 505618)
        self.assertEqual(infer_only, 470538)


if __name__ == "__main__":
    unittest.main()
