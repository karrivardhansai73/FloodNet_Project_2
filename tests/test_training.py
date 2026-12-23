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
from src.train import (PolynomialLRScheduler, _freeze_backbone_batch_norm, _loss_denominator,
                       _scaler, build_checkpoint, get_selection_metric, is_new_best, load_checkpoint,
                       train_one_epoch, validate)
from src.utils import sha256_file, write_history


class TinySegmentationModel(nn.Module):
    """Fast synthetic model with PSPNet-like training/evaluation output dictionaries."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Conv2d(3, 4, 1)
        self.batch_norm = nn.BatchNorm2d(4)
        self.pyramid_pooling = nn.Conv2d(4, 4, 1)
        self.main_head = nn.Conv2d(4, 2, 1)
        self.auxiliary_head = nn.Conv2d(4, 2, 1)

    def forward(self, images):
        features = self.pyramid_pooling(self.batch_norm(self.backbone(images)))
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

    def test_loss_aggregation_matches_manual_weighted_reference(self):
        """Independent numerator tensors preserve different main, aux, and total means."""
        self.optimizer = SGD(self.model.parameters(), lr=0.0)
        self.criterion = SegmentationCrossEntropyLoss(torch.tensor([1.0, 4.0]), num_classes=2, auxiliary_loss_weight=0.4)
        self.model.train()
        main_sum = aux_sum = denominator_sum = 0.0
        with torch.no_grad():
            for images, targets in self.loader:
                losses = self.criterion(self.model(images), targets)
                denominator = _loss_denominator(self.criterion, targets).item()
                main_sum += losses["main"].item() * denominator
                aux_sum += losses["aux"].item() * denominator
                denominator_sum += denominator
        result = train_one_epoch(self.model, self.loader, self.criterion, self.optimizer, self.scheduler,
                                 torch.device("cpu"), _scaler(torch.device("cpu"), False), False, num_classes=2)
        expected_main, expected_aux = main_sum / denominator_sum, aux_sum / denominator_sum
        self.assertAlmostEqual(result["train_main_loss"], expected_main, places=6)
        self.assertAlmostEqual(result["train_aux_loss"], expected_aux, places=6)
        self.assertAlmostEqual(result["train_total_loss"], expected_main + 0.4 * expected_aux, places=6)
        self.assertNotAlmostEqual(result["train_main_loss"], result["train_total_loss"], places=6)

    def test_validation_matches_manual_cross_entropy_and_does_not_update(self):
        """Validation uses independent numerator/denominator and leaves parameters untouched."""
        self.model.eval()
        before = [parameter.detach().clone() for parameter in self.model.parameters()]
        numerator = denominator_total = 0.0
        with torch.no_grad():
            for images, targets in self.loader:
                loss = self.criterion({"out": self.model(images)["out"]}, targets)["main"]
                denominator = _loss_denominator(self.criterion, targets).item()
                numerator += loss.item() * denominator
                denominator_total += denominator
        result = validate(self.model, self.loader, self.criterion, torch.device("cpu"), num_classes=2)
        self.assertAlmostEqual(result["val_main_loss"], numerator / denominator_total, places=6)
        self.assertTrue(all(torch.equal(old, new) for old, new in zip(before, self.model.parameters())))

    def test_auxiliary_gradients_and_batch_norm_freeze_keep_training_mode(self):
        """BatchNorm statistics freeze without removing auxiliary loss or its gradients."""
        self.model.train()
        _freeze_backbone_batch_norm(self.model)
        self.assertTrue(self.model.training)
        self.assertFalse(self.model.batch_norm.training)
        outputs = self.model(next(iter(self.loader))[0])
        self.assertIn("aux", outputs)
        losses = self.criterion(outputs, next(iter(self.loader))[1])
        losses["total"].backward()
        self.assertTrue(any(parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
                            for parameter in self.model.auxiliary_head.parameters()))

    def test_checkpoint_selection_obeys_explicit_configuration(self):
        """Future best-model selection key maps foreground intent to foreground history value."""
        row = {"val_foreground_miou": 0.51, "val_mean_iou": 0.63, "val_flood_critical_miou": 0.32,
               "val_pixel_accuracy": 0.85}
        self.assertEqual(get_selection_metric(row, "validation_foreground_miou"), 0.51)
        self.assertEqual(get_selection_metric(row, "validation_mean_iou"), 0.63)
        later_row = {**row, "val_foreground_miou": 0.52, "val_mean_iou": 0.60}
        self.assertTrue(is_new_best(get_selection_metric(later_row, "validation_foreground_miou"),
                                    get_selection_metric(row, "validation_foreground_miou")))
        self.assertFalse(is_new_best(float("nan"), 0.51))
        with self.assertRaises(ValueError):
            get_selection_metric(row, "not_a_metric")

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
