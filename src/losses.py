"""Training-only class weights and differentiable weighted segmentation loss."""

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Union

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class TrainingClassStatistics:
    """Validated training-set frequencies in ascending FloodNet class-ID order."""

    frequencies: Tensor
    missing_classes: List[int]


def load_training_class_statistics(path: Union[str, Path], num_classes: int = 10) -> TrainingClassStatistics:
    """Read only the splitter's top-level ``pixel_frequencies`` JSON object."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Training statistics file does not exist: {path}")
    with path.open("r", encoding="utf-8") as statistics_file:
        document = json.load(statistics_file)
    frequencies = document.get("pixel_frequencies")
    if not isinstance(frequencies, Mapping):
        raise ValueError("Expected top-level 'pixel_frequencies' object from split_dataset.py.")
    ordered = []
    for class_id in range(num_classes):
        value = frequencies.get(str(class_id), frequencies.get(class_id))
        if value is None:
            raise ValueError(f"Training statistics are missing frequency for class ID {class_id}.")
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid frequency for class ID {class_id}: {value!r}")
        ordered.append(float(value))
    frequency_tensor = torch.tensor(ordered, dtype=torch.float32)
    total = float(frequency_tensor.sum())
    if not math.isfinite(total) or total <= 0 or not math.isclose(total, 1.0, rel_tol=1e-4, abs_tol=1e-6):
        raise ValueError(f"Training frequencies must be finite, nonnegative, and sum to 1; got {total}.")
    return TrainingClassStatistics(frequency_tensor, torch.where(frequency_tensor == 0)[0].tolist())


def calculate_class_weights(statistics: TrainingClassStatistics, strategy: str = "inverse_sqrt_frequency",
                            epsilon: float = 1e-8, allow_missing: bool = False) -> Tensor:
    """Return float32 weights ordered by class ID, using training statistics only."""
    if strategy not in {"none", "inverse_frequency", "inverse_sqrt_frequency"}:
        raise ValueError("strategy must be 'none', 'inverse_frequency', or 'inverse_sqrt_frequency'.")
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be a finite positive number.")
    frequencies = statistics.frequencies.float()
    if statistics.missing_classes and strategy != "none":
        message = f"Training classes with zero frequency: {statistics.missing_classes}."
        if not allow_missing:
            raise ValueError(message + " Refusing to assign misleading frequency-based weights.")
        warnings.warn(message + " Their weights are set to zero because they cannot be learned from absent pixels.", stacklevel=2)
    if strategy == "none":
        return torch.ones_like(frequencies, dtype=torch.float32)
    positive = frequencies > 0
    weights = torch.zeros_like(frequencies, dtype=torch.float32)
    if strategy == "inverse_frequency":
        weights[positive] = 1.0 / (frequencies[positive] + epsilon)
    else:
        weights[positive] = 1.0 / torch.sqrt(frequencies[positive] + epsilon)
    weights[positive] /= weights[positive].mean()
    if not torch.isfinite(weights).all():
        raise ValueError("Calculated class weights are not finite.")
    return weights


class SegmentationCrossEntropyLoss(nn.Module):
    """Compute main and optional auxiliary weighted cross-entropy losses."""

    def __init__(self, class_weights: Optional[Tensor] = None, num_classes: int = 10,
                 auxiliary_loss_weight: float = 0.4, ignore_index: int = 255) -> None:
        """Create a CrossEntropyLoss criterion and retain its weight as a buffer."""
        super().__init__()
        if num_classes < 2 or not 0 <= auxiliary_loss_weight:
            raise ValueError("num_classes must be at least 2 and auxiliary_loss_weight cannot be negative.")
        if class_weights is not None:
            class_weights = class_weights.detach().to(dtype=torch.float32)
            if class_weights.ndim != 1 or class_weights.numel() != num_classes or not torch.isfinite(class_weights).all():
                raise ValueError("class_weights must be a finite float vector with one entry per class.")
        self.num_classes = num_classes
        self.auxiliary_loss_weight = auxiliary_loss_weight
        self.ignore_index = ignore_index
        # CrossEntropyLoss registers the supplied weight as a module buffer and moves it with .to(device).
        self.cross_entropy = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index, reduction="mean")

    def forward(self, outputs: Mapping[str, Tensor], targets: Tensor) -> Dict[str, Tensor]:
        """Return differentiable ``total``, ``main``, and optional ``aux`` loss tensors."""
        if "out" not in outputs:
            raise ValueError("Model outputs must contain main logits under key 'out'.")
        self._validate_logits_and_targets(outputs["out"], targets, "out")
        valid_targets = targets != self.ignore_index
        if not torch.any(valid_targets):
            raise ValueError("All target pixels use ignore_index; cross-entropy would be undefined.")
        main_loss = self.cross_entropy(outputs["out"], targets)
        result = {"main": main_loss, "total": main_loss}
        if "aux" in outputs:
            self._validate_logits_and_targets(outputs["aux"], targets, "aux")
            auxiliary_loss = self.cross_entropy(outputs["aux"], targets)
            result["aux"] = auxiliary_loss
            result["total"] = main_loss + self.auxiliary_loss_weight * auxiliary_loss
        return result

    def _validate_logits_and_targets(self, logits: Tensor, targets: Tensor, output_name: str) -> None:
        """Reject wrong shapes, dtypes, non-finite logits, and invalid nonignored IDs."""
        if logits.ndim != 4 or logits.shape[1] != self.num_classes:
            raise ValueError(f"{output_name} logits must have shape [B, {self.num_classes}, H, W].")
        if targets.ndim != 3 or targets.dtype != torch.int64:
            raise ValueError("targets must have shape [B, H, W] and dtype torch.int64.")
        if logits.shape[0] != targets.shape[0] or logits.shape[-2:] != targets.shape[-2:]:
            raise ValueError(f"{output_name} logits and targets must share batch and spatial dimensions.")
        if not torch.isfinite(logits).all():
            raise ValueError(f"{output_name} logits contain NaN or infinity.")
        valid_targets = targets[targets != self.ignore_index]
        if valid_targets.numel() and (valid_targets.min() < 0 or valid_targets.max() >= self.num_classes):
            raise ValueError(f"targets contain class IDs outside 0 to {self.num_classes - 1}.")
