"""Verify Phase 4 loss and metrics with Drive statistics plus synthetic tensors."""

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.losses import (SegmentationCrossEntropyLoss, calculate_class_weights,
                        load_training_class_statistics)
from src.metrics import SegmentationMetrics
from src.model import PSPNet

STATISTICS_PATH = Path("/content/drive/MyDrive/FloodNet-Project/splits/training_class_statistics.json")


def main() -> None:
    """Run non-training Phase 4 checks; printed values are synthetic except Drive frequencies."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    statistics = load_training_class_statistics(STATISTICS_PATH)
    weights = calculate_class_weights(statistics, strategy="inverse_sqrt_frequency")
    print("Training-only class frequencies:", statistics.frequencies.tolist())
    print("Missing training classes:", statistics.missing_classes)
    print("Inverse-square-root weights:", weights.tolist())
    assert torch.isfinite(weights).all()

    criterion = SegmentationCrossEntropyLoss(weights.to(device), num_classes=10, auxiliary_loss_weight=0.4)
    targets = torch.randint(0, 10, (2, 4, 4), device=device)
    main_logits = torch.randn(2, 10, 4, 4, device=device, requires_grad=True)
    auxiliary_logits = torch.randn(2, 10, 4, 4, device=device, requires_grad=True)
    losses = criterion({"out": main_logits, "aux": auxiliary_logits}, targets)
    losses["total"].backward()
    assert torch.isfinite(main_logits.grad).all() and torch.isfinite(auxiliary_logits.grad).all()
    print("Synthetic losses:", {name: value.item() for name, value in losses.items()})

    target_mask = torch.tensor([[[0, 1, 1], [3, 0, 2]]], device=device)
    predicted_mask = torch.tensor([[[0, 1, 3], [3, 2, 2]]], device=device)
    metrics = SegmentationMetrics(num_classes=10, ignore_index=255, device=device)
    metrics.update(predicted_mask, target_mask)
    report = metrics.compute()
    print("Synthetic confusion matrix (rows=ground truth, columns=prediction):\n", report["confusion_matrix"].cpu())
    print("Synthetic pixel accuracy:", report["pixel_accuracy"].item())
    print("Synthetic class-wise IoU:", report["iou"].cpu().tolist())
    print("Synthetic foreground mIoU:", report["foreground_mean_iou"].item())
    print("Synthetic class-wise Dice:", report["dice"].cpu().tolist())

    # Interface-only integration check: no real data, pretrained download, or training.
    model = PSPNet(pretrained=False).to(device).eval()
    with torch.no_grad():
        outputs = model(torch.randn(1, 3, 64, 64, device=device))
    assert set(outputs) == {"out"} and outputs["out"].shape == (1, 10, 64, 64)
    print("PSPNet synthetic integration check: passed. No values above are FloodNet performance.")


if __name__ == "__main__":
    main()
