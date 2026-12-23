"""Deterministic synthetic tests for class weights and segmentation loss."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.losses import (SegmentationCrossEntropyLoss, TrainingClassStatistics,
                        calculate_class_weights, load_training_class_statistics)


class LossTests(unittest.TestCase):
    """Exercise ordering, missing-frequency policy, losses, and gradients."""

    def test_statistics_order_and_inverse_sqrt_weights(self):
        """JSON insertion order must not change the class-ID weight order."""
        frequencies = {str(index): (index + 1) / 55 for index in reversed(range(10))}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training_class_statistics.json"
            path.write_text(json.dumps({"pixel_frequencies": frequencies}), encoding="utf-8")
            statistics = load_training_class_statistics(path)
        weights = calculate_class_weights(statistics)
        self.assertTrue(torch.isclose(statistics.frequencies[0], torch.tensor(1 / 55)))
        self.assertEqual(weights.dtype, torch.float32)
        self.assertTrue(torch.isclose(weights.mean(), torch.tensor(1.0)))
        self.assertGreater(weights[0], weights[9])

    def test_missing_frequency_requires_explicit_policy(self):
        """Absent classes cannot silently receive huge inverse-frequency weights."""
        statistics = TrainingClassStatistics(torch.tensor([0.5, 0.5, 0.0]), [2])
        with self.assertRaises(ValueError):
            calculate_class_weights(statistics)
        weights = calculate_class_weights(statistics, allow_missing=True)
        self.assertEqual(weights[2].item(), 0.0)
        self.assertTrue(torch.isfinite(weights).all())

    def test_main_and_auxiliary_loss_are_differentiable(self):
        """Auxiliary loss changes total loss and gradients reach both logits."""
        criterion = SegmentationCrossEntropyLoss(num_classes=3, auxiliary_loss_weight=0.4)
        targets = torch.tensor([[[0, 1], [2, 1]]], dtype=torch.int64)
        main_logits = torch.randn(1, 3, 2, 2, requires_grad=True)
        auxiliary_logits = torch.randn(1, 3, 2, 2, requires_grad=True)
        result = criterion({"out": main_logits, "aux": auxiliary_logits}, targets)
        self.assertIn("aux", result)
        self.assertTrue(torch.isclose(result["total"], result["main"] + 0.4 * result["aux"]))
        result["total"].backward()
        self.assertTrue(torch.isfinite(main_logits.grad).all())
        self.assertTrue(torch.isfinite(auxiliary_logits.grad).all())

    def test_main_only_and_invalid_targets(self):
        """Evaluation output works, while malformed and fully ignored targets fail clearly."""
        criterion = SegmentationCrossEntropyLoss(num_classes=3, ignore_index=255)
        logits = torch.randn(1, 3, 2, 2, requires_grad=True)
        valid = torch.zeros((1, 2, 2), dtype=torch.int64)
        self.assertEqual(set(criterion({"out": logits}, valid)), {"main", "total"})
        with self.assertRaises(ValueError):
            criterion({"out": logits}, torch.full((1, 2, 2), 255, dtype=torch.int64))
        with self.assertRaises(ValueError):
            criterion({"out": logits}, torch.ones((1, 2, 2), dtype=torch.float32))
        with self.assertRaises(ValueError):
            criterion({"out": logits}, torch.full((1, 2, 2), 3, dtype=torch.int64))
        with self.assertRaises(ValueError):
            criterion({"out": logits}, torch.zeros((1, 2, 3), dtype=torch.int64))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable on this test runtime.")
    def test_cuda_loss_and_weights(self):
        """Criterion buffers and gradient calculation work on CUDA when available."""
        criterion = SegmentationCrossEntropyLoss(torch.ones(3), num_classes=3).cuda()
        logits = torch.randn(1, 3, 2, 2, device="cuda", requires_grad=True)
        result = criterion({"out": logits}, torch.zeros((1, 2, 2), device="cuda", dtype=torch.int64))
        result["total"].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
