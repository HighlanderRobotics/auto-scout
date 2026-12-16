"""No external downloads or match videos required."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from app import backend
from compare_runs import compare_local
from evaluate_identity_holdout import windows
import identity_metric as metric


def tracks(*labels):
    return {"frames": [{"t": i / 5, "robots": [{"track": k} for k in group]}
                       for i, group in enumerate(labels)]}


class FrozenAppearanceTests(unittest.TestCase):
    def test_naming_modes_and_legacy_client(self):
        self.assertEqual(backend.naming_flags({}), [])
        self.assertEqual(backend.naming_flags({"quick": True}), ["--metric-steps", "800"])
        self.assertEqual(backend.naming_flags({"naming": "frozen"}), ["--appearance", "frozen"])
        with self.assertRaises(ValueError):
            backend.naming_flags({"naming": "typo"})

    def test_local_comparison_preserves_unknowns_and_checks_alignment(self):
        def run(teams):
            return {"frame": {"robots": [dict(track=i, box=[i, 1, 2, 3], team=t)
                                          for i, t in enumerate(teams)]}}
        a = run(["1", "2", "unknown", "4"])
        b = run(["1", "unknown", "3", "5"])
        self.assertEqual(compare_local(a, b), dict(same=1, changed_team=1, newly_named=1, newly_unknown=1))
        b["frame"]["robots"][0]["track"] = 42
        with self.assertRaises(ValueError):
            compare_local(a, b)

    def test_non_overlapping_holdouts(self):
        spans = list(windows(6.2, 171.0, 4))
        for t in [6.2, 47.4, 88.6, 129.8, 171.0] + [left for left, _ in spans]:
            self.assertEqual(sum(left <= t <= right for left, right in spans), 1)

    def test_normalization_handles_constant_or_missing_detections(self):
        x = np.ones((2, 5), dtype=np.float32)
        result = metric.normalize_frozen(x, tracks([1], [], [1]))
        self.assertTrue(np.isfinite(result).all())
        with self.assertRaises(ValueError):
            metric.normalize_frozen(x, tracks([1]))

    def test_smoothing_tracks_identity_across_row_permutations(self):
        raw = np.random.default_rng(7).random((6, 8)).astype(np.float32)
        expected = metric.normalize_frozen(raw, tracks([1, 2], [1, 2], [1, 2]))
        order = [0, 1, 3, 2, 4, 5]
        actual = metric.normalize_frozen(raw[order], tracks([1, 2], [2, 1], [1, 2]))
        np.testing.assert_allclose(actual, expected[order], atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(actual, axis=1), 1, atol=1e-5)

    def test_frozen_cache_reused_by_solve_without_training(self):
        x = np.eye(2, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp, patch.object(metric, "train") as train, \
                patch.object(metric, "frozen_features", return_value=x) as encode:
            out = Path(tmp)
            tr = tracks([1, 2])
            metric.prepare({}, tr, out, mode="frozen")
            np.testing.assert_array_equal(metric.prepare({}, tr, out), x)
            self.assertEqual(json.loads((out / "metric_config.json").read_text())["steps"], 0)
            self.assertFalse((out / "metric_net.pt").exists())
            with self.assertRaises(ValueError):
                metric.prepare({}, tr, out, steps=800)
            train.assert_not_called()
            encode.assert_called_once()

    def test_legacy_cache_and_invalid_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            x = np.eye(2)
            np.savez(out / "metric_embeddings.npz", features=x)
            np.testing.assert_array_equal(metric.prepare({}, tracks([1, 2]), out), x)
            with self.assertRaisesRegex(ValueError, "Detection count"):
                metric.prepare({}, tracks([1]), out)
            for opts in (dict(mode="frozen"), dict(mode="frozen", steps=800), dict(steps=0)):
                with self.assertRaises(ValueError):
                    metric.prepare({}, tracks([1, 2]), out, **opts)

    @unittest.skipUnless(importlib.util.find_spec("torchvision"), "requires torchvision")
    def test_real_cpu_forward_uses_no_gradients_or_downloads(self):
        import torch
        from torchvision.models import resnet18
        model = resnet18(weights=None)
        crops = np.random.default_rng(23).integers(0, 256, (3, 140, 176, 3), dtype=np.uint8)
        with patch("torchvision.models.resnet18", return_value=model), \
                patch.object(metric, "_crops", return_value=iter(crops)):
            features = metric.frozen_features({}, tracks([1, 2], [1]), "cpu", chunk=2)
        self.assertEqual(features.shape, (3, 1024))
        self.assertFalse(model.training)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        self.assertTrue(torch.isfinite(torch.from_numpy(features)).all())


if __name__ == "__main__":
    unittest.main()
