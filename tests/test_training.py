"""Synthetic tests for training scheduler, loops, checkpoints, and history."""

import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.optim import SGD
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.losses import SegmentationCrossEntropyLoss
from src.train import PolynomialLRScheduler, _scaler, build_checkpoint, load_checkpoint, train_one_epoch, validate
from src.utils import sha256_file, write_history


class TinySegmentationModel(nn.Module):
    """Fast synthetic model with PSPNet-like training/evaluation output dictionaries."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Conv2d(3, 4, 1)
        self.pyramid_pooling = nn.Conv2d(4, 4, 1)
        self.main_head = nn.Conv2d(4, 2, 1)
        self.auxiliary_head = nn.Conv2d(4, 2, 1)

    def forward(self, images):
        features = self.pyramid_pooling(self.backbone(images))
        output = {"out": self.main_head(features)}
        if self.training:
            output["aux"] = self.auxiliary_head(features)
        return output


class TrainingTests(unittest.TestCase):
    """Check CPU-safe behavior without real FloodNet files or pretrained weights."""

    def setUp(self):
        torch.manual_seed(42)
        images = torch.randn(4, 3, 8, 8)
        masks = torch.randint(0, 2, (4, 8, 8), dtype=torch.int64)
        self.loader = DataLoader(TensorDataset(images, masks), batch_size=2, shuffle=False)
        self.model = TinySegmentationModel()
        self.criterion = SegmentationCrossEntropyLoss(torch.ones(2), num_classes=2)
        self.optimizer = SGD(self.model.parameters(), lr=0.1)
        self.scheduler = PolynomialLRScheduler(self.optimizer, total_steps=2, power=0.9)

    def test_scheduler_beginning_middle_end_and_state(self):
        """Polynomial decay is initial at zero, positive midway, and zero at total steps."""
        self.assertEqual(self.scheduler.get_factor(0), 1.0)
        self.assertGreater(self.scheduler.get_factor(1), 0.0)
        self.assertEqual(self.scheduler.get_factor(2), 0.0)
        state = self.scheduler.state_dict()
        restored = PolynomialLRScheduler(self.optimizer, total_steps=2)
        restored.load_state_dict(state)
        self.assertEqual(restored.current_step, 0)

    def test_training_validation_and_optimizer_update(self):
        """One synthetic epoch changes parameters, emits metrics, and validates main head only."""
        original = self.model.main_head.weight.detach().clone()
        result = train_one_epoch(self.model, self.loader, self.criterion, self.optimizer, self.scheduler,
                                 torch.device("cpu"), _scaler(torch.device("cpu"), False), False, num_classes=2)
        validation = validate(self.model, self.loader, self.criterion, torch.device("cpu"), num_classes=2)
        self.assertFalse(torch.equal(original, self.model.main_head.weight))
        self.assertEqual(result["optimizer_updates"], 2)
        self.assertIn("train_foreground_miou", result)
        self.assertIn("val_main_loss", validation)
        self.assertTrue(torch.isfinite(torch.tensor(result["train_total_loss"])))

    def test_checkpoint_resume_and_history_serialization(self):
        """A full synthetic checkpoint restores model/scheduler and writes JSON/CSV history."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split = root / "train.json"
            split.write_text("[]", encoding="utf-8")
            hashes = {"train": sha256_file(split), "val": sha256_file(split)}
            scaler = _scaler(torch.device("cpu"), False)
            payload = build_checkpoint(self.model, self.optimizer, self.scheduler, scaler, 0, 0.2, 1,
                                       [{"epoch": 1, "value": float("nan")}], {"model": "tiny"}, hashes)
            checkpoint_path = root / "last_checkpoint.pth"
            from src.utils import safe_torch_save
            safe_torch_save(payload, checkpoint_path)
            restored_model = TinySegmentationModel()
            restored_optimizer = SGD(restored_model.parameters(), lr=0.1)
            restored_scheduler = PolynomialLRScheduler(restored_optimizer, total_steps=2)
            restored = load_checkpoint(checkpoint_path, restored_model, restored_optimizer, restored_scheduler,
                                       _scaler(torch.device("cpu"), False), hashes, torch.device("cpu"))
            self.assertEqual(restored["completed_epoch"], 0)
            write_history(restored["history"], root)
            self.assertTrue((root / "history.json").is_file())
            self.assertTrue((root / "history.csv").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
