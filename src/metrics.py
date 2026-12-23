"""Dataset-level confusion-matrix accumulation and segmentation metrics."""

from typing import Dict, List, Optional, Union

import torch
from torch import Tensor


class SegmentationMetrics:
    """Accumulate ground-truth-row, prediction-column counts across batches."""

    def __init__(self, num_classes: int = 10, ignore_index: Optional[int] = 255,
                 device: Optional[Union[str, torch.device]] = None) -> None:
        """Create an int64 confusion matrix; background remains class zero."""
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion_matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)

    def reset(self) -> None:
        """Clear all accumulated pixels without replacing the matrix device."""
        self.confusion_matrix.zero_()

    def update(self, predictions_or_logits: Tensor, targets: Tensor) -> None:
        """Add one logits or class-mask batch using vectorized ``torch.bincount``."""
        predictions = self._to_predictions(predictions_or_logits, targets)
        if targets.ndim != 3 or targets.dtype != torch.int64:
            raise ValueError("targets must have shape [B, H, W] and dtype torch.int64.")
        if predictions.shape != targets.shape:
            raise ValueError("predictions and targets must share shape [B, H, W].")
        if predictions.device != self.confusion_matrix.device:
            raise ValueError("Metric accumulator and inputs must be on the same device.")
        valid = torch.ones_like(targets, dtype=torch.bool)
        if self.ignore_index is not None:
            valid &= targets != self.ignore_index
        valid_targets, valid_predictions = targets[valid], predictions[valid]
        self._validate_class_ids(valid_targets, "targets")
        self._validate_class_ids(valid_predictions, "predictions")
        encoded = valid_targets * self.num_classes + valid_predictions
        counts = torch.bincount(encoded, minlength=self.num_classes ** 2)
        self.confusion_matrix += counts.reshape(self.num_classes, self.num_classes).to(torch.int64)

    def _to_predictions(self, values: Tensor, targets: Tensor) -> Tensor:
        """Use argmax for [B,C,H,W] logits or accept direct integer [B,H,W] masks."""
        if values.ndim == 4:
            if values.shape[1] != self.num_classes or values.shape[0] != targets.shape[0] or values.shape[-2:] != targets.shape[-2:]:
                raise ValueError(f"logits must have shape [B, {self.num_classes}, H, W] matching targets.")
            if not torch.isfinite(values).all():
                raise ValueError("logits contain NaN or infinity.")
            return torch.argmax(values, dim=1).to(torch.int64)
        if values.ndim == 3 and values.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            return values.to(torch.int64)
        raise ValueError("Provide logits [B, C, H, W] or an integer predicted mask [B, H, W].")

    def _validate_class_ids(self, values: Tensor, name: str) -> None:
        """Check nonempty flattened IDs before they enter bincount indexing."""
        if values.numel() and (values.min() < 0 or values.max() >= self.num_classes):
            raise ValueError(f"{name} contain class IDs outside 0 to {self.num_classes - 1}.")

    def compute(self) -> Dict[str, Union[Tensor, List[int]]]:
        """Compute metrics from all accumulated pixels, preserving undefined values as NaN."""
        matrix = self.confusion_matrix.to(torch.float64)
        true_counts, predicted_counts = matrix.sum(dim=1), matrix.sum(dim=0)
        true_positives = torch.diag(matrix)
        false_positives, false_negatives = predicted_counts - true_positives, true_counts - true_positives
        precision = _safe_divide(true_positives, predicted_counts)
        recall = _safe_divide(true_positives, true_counts)
        union = true_positives + false_positives + false_negatives
        iou = _safe_divide(true_positives, union)
        dice = _safe_divide(2 * true_positives, 2 * true_positives + false_positives + false_negatives)
        total = matrix.sum()
        pixel_accuracy = _safe_scalar_divide(true_positives.sum(), total)
        flood_class_ids = [class_id for class_id in (1, 3) if class_id < self.num_classes]
        flood_critical = _nanmean(iou[torch.tensor(flood_class_ids, device=iou.device)]) if flood_class_ids else torch.tensor(float("nan"), device=iou.device)
        return {
            "confusion_matrix": self.confusion_matrix.clone(), "pixel_accuracy": pixel_accuracy,
            "precision": precision, "recall": recall, "iou": iou, "dice": dice,
            "mean_iou": _nanmean(iou), "foreground_mean_iou": _nanmean(iou[1:]),
            "mean_dice": _nanmean(dice), "foreground_mean_dice": _nanmean(dice[1:]),
            "flood_critical_mean_iou": flood_critical,
            "ground_truth_pixel_counts": true_counts.to(torch.int64),
            "prediction_pixel_counts": predicted_counts.to(torch.int64),
            "undefined_iou_classes": torch.where(torch.isnan(iou))[0].tolist(),
            "undefined_precision_classes": torch.where(torch.isnan(precision))[0].tolist(),
            "undefined_recall_classes": torch.where(torch.isnan(recall))[0].tolist(),
        }


def _safe_divide(numerator: Tensor, denominator: Tensor) -> Tensor:
    """Divide elementwise and mark zero-denominator values as undefined NaN."""
    result = torch.full_like(numerator, torch.nan, dtype=torch.float64)
    defined = denominator != 0
    result[defined] = numerator[defined] / denominator[defined]
    return result


def _safe_scalar_divide(numerator: Tensor, denominator: Tensor) -> Tensor:
    """Return NaN rather than a deceptive zero when no pixels were evaluated."""
    return numerator / denominator if denominator.item() != 0 else torch.tensor(float("nan"), device=numerator.device)


def _nanmean(values: Tensor) -> Tensor:
    """Return NaN if all values are undefined, otherwise mean only defined values."""
    defined = values[~torch.isnan(values)]
    return defined.mean() if defined.numel() else torch.tensor(float("nan"), device=values.device)
