"""Synthetic, internet-free tests for the PSPNet model architecture."""

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import PSPNet


class PSPNetTests(unittest.TestCase):
    """Check model interfaces and shapes without downloading pretrained weights."""

    @classmethod
    def setUpClass(cls):
        """Create one untrained model shared by the synthetic tests."""
        cls.model = PSPNet(pretrained=False)

    def test_backbone_and_ppm_shapes(self):
        """Check output-stride-eight stage dimensions for a 128-square input."""
        self.model.eval()
        with torch.no_grad():
            features = self.model.backbone(torch.randn(1, 3, 128, 128))
            pooled, branches = self.model.pyramid_pooling.forward_with_branches(features["layer4"])
        self.assertEqual(tuple(features["layer3"].shape), (1, 1024, 16, 16))
        self.assertEqual(tuple(features["layer4"].shape), (1, 2048, 16, 16))
        self.assertEqual(tuple(pooled.shape), (1, 4096, 16, 16))
        self.assertTrue(all(tuple(branch.shape) == (1, 512, 16, 16) for branch in branches))

    def test_train_and_evaluation_output_interface(self):
        """Check auxiliary logits occur only in training mode and labels are valid."""
        image = torch.randn(1, 3, 64, 64)
        self.model.train()
        training_outputs = self.model(image)
        self.assertEqual(set(training_outputs), {"out", "aux"})
        self.assertEqual(tuple(training_outputs["out"].shape), (1, 10, 64, 64))
        self.assertEqual(tuple(training_outputs["aux"].shape), (1, 10, 64, 64))
        self.assertTrue(torch.isfinite(training_outputs["out"]).all())
        self.model.eval()
        with torch.no_grad():
            evaluation_outputs = self.model(image)
        self.assertEqual(set(evaluation_outputs), {"out"})
        predicted_mask = torch.argmax(evaluation_outputs["out"], dim=1)
        self.assertEqual(tuple(predicted_mask.shape), (1, 64, 64))
        self.assertTrue(((predicted_mask >= 0) & (predicted_mask < 10)).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
