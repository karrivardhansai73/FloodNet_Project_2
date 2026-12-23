"""Deterministic manual checks for segmentation confusion-matrix metrics."""

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import SegmentationMetrics


class MetricsTests(unittest.TestCase):
    """Check perfect, incorrect, absent, ignored, and accumulated pixels."""

    def test_perfect_segmentation_and_reset(self):
        """Perfect class masks have one-valued defined IoU/Dice and reset clears state."""
        metrics = SegmentationMetrics(num_classes=3)
        target = torch.tensor([[[0, 1], [2, 1]]])
        metrics.update(target, target)
        result = metrics.compute()
        self.assertEqual(result["pixel_accuracy"].item(), 1.0)
        self.assertTrue(torch.allclose(result["iou"], torch.ones(3, dtype=torch.float64)))
        metrics.reset()
        self.assertEqual(metrics.confusion_matrix.sum().item(), 0)

    def test_partial_confusion_and_batch_accumulation(self):
        """Rows are targets and columns predictions across two updates."""
        metrics = SegmentationMetrics(num_classes=3)
        metrics.update(torch.tensor([[[0, 2]]]), torch.tensor([[[0, 1]]]))
        metrics.update(torch.tensor([[[1, 2]]]), torch.tensor([[[1, 2]]]))
        expected = torch.tensor([[1, 0, 0], [0, 1, 1], [0, 0, 1]], dtype=torch.int64)
        self.assertTrue(torch.equal(metrics.confusion_matrix, expected))
        result = metrics.compute()
        self.assertAlmostEqual(result["pixel_accuracy"].item(), 0.75)
        self.assertAlmostEqual(result["iou"][1].item(), 0.5)

    def test_absent_and_false_positive_classes(self):
        """Absent both is undefined, but absent GT with false prediction has IoU zero."""
        metrics = SegmentationMetrics(num_classes=3)
        metrics.update(torch.tensor([[[2, 0]]]), torch.tensor([[[0, 0]]]))
        result = metrics.compute()
        self.assertTrue(torch.isnan(result["iou"][1]))
        self.assertEqual(result["iou"][2].item(), 0.0)
        self.assertEqual(result["undefined_iou_classes"], [1])

    def test_completely_incorrect_segmentation(self):
        """A class predicted entirely as another class has zero IoU and Dice."""
        metrics = SegmentationMetrics(num_classes=2)
        metrics.update(torch.ones((1, 2, 2), dtype=torch.int64), torch.zeros((1, 2, 2), dtype=torch.int64))
        result = metrics.compute()
        self.assertEqual(result["pixel_accuracy"].item(), 0.0)
        self.assertEqual(result["iou"][0].item(), 0.0)
        self.assertEqual(result["dice"][0].item(), 0.0)

    def test_ignore_logits_and_invalid_values(self):
        """Ignore pixels do not count, logits use argmax, and invalid IDs are rejected."""
        metrics = SegmentationMetrics(num_classes=3, ignore_index=255)
        target = torch.tensor([[[0, 255]]])
        logits = torch.tensor([[[[5.0, 0.0]], [[0.0, 6.0]], [[0.0, 0.0]]]])
        metrics.update(logits, target)
        self.assertEqual(metrics.confusion_matrix.sum().item(), 1)
        with self.assertRaises(ValueError):
            metrics.update(torch.tensor([[[3]]]), torch.tensor([[[0]]]))
        with self.assertRaises(ValueError):
            metrics.update(torch.zeros((1, 2, 1, 1)), torch.zeros((1, 2, 2), dtype=torch.int64))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable on this test runtime.")
    def test_cuda_accumulator(self):
        """The same int64 accumulation runs on CUDA when a GPU is available."""
        metrics = SegmentationMetrics(num_classes=2, device="cuda")
        target = torch.tensor([[[0, 1]]], device="cuda")
        metrics.update(target, target)
        self.assertEqual(metrics.compute()["pixel_accuracy"].item(), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
