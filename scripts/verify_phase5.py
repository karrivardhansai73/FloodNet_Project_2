"""Explicit Phase 5 checks: synthetic, one-step smoke, overfit diagnostic, or pilot."""

import argparse
import copy
import sys
import time
from pathlib import Path

import torch
from torch.optim import SGD
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import FloodNetDataset
from src.losses import SegmentationCrossEntropyLoss, calculate_class_weights, load_training_class_statistics
from src.model import PSPNet
from src.train import (PolynomialLRScheduler, _make_loaders, _scaler, run_training,
                       train_one_epoch, validate)
from src.transforms import build_transforms
from src.utils import load_yaml, set_seed


def components(config, device):
    """Build fresh architecture/loss/optimizer components for an independent check."""
    stats = load_training_class_statistics(Path(config["paths"]["split_manifest_dir"]) / "training_class_statistics.json")
    weights = calculate_class_weights(stats, config["training"]["class_weight_strategy"], config["training"]["class_weight_epsilon"])
    model = PSPNet(num_classes=10, backbone="resnet101", pretrained=config["model"]["pretrained"], output_stride=8,
                   pyramid_bins=config["model"]["pyramid_bins"], dropout=config["model"]["dropout"], auxiliary_head=True).to(device)
    criterion = SegmentationCrossEntropyLoss(weights.to(device), 10, config["training"]["auxiliary_loss_weight"], config["training"]["ignore_index"]).to(device)
    optimizer = SGD(model.parameters(), lr=config["training"]["learning_rate"], momentum=config["training"]["momentum"], weight_decay=config["training"]["weight_decay"])
    return model, criterion, optimizer


def synthetic(config):
    """Run lightweight CPU/GPU loop behavior without reading dataset images."""
    from tests.test_training import TinySegmentationModel
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinySegmentationModel().to(device)
    criterion = SegmentationCrossEntropyLoss(torch.ones(2, device=device), num_classes=2)
    optimizer = SGD(model.parameters(), lr=0.1)
    scheduler = PolynomialLRScheduler(optimizer, total_steps=2)
    images, masks = torch.randn(4, 3, 8, 8), torch.randint(0, 2, (4, 8, 8), dtype=torch.int64)
    loader = DataLoader(list(zip(images, masks)), batch_size=2)
    result = train_one_epoch(model, loader, criterion, optimizer, scheduler, device, _scaler(device, False), False, num_classes=2)
    validation = validate(model, loader, criterion, device, num_classes=2)
    print("Synthetic verification passed:", result, validation)


def smoke(config, batch_size):
    """Run exactly one 512-square real training step; never save it as baseline state."""
    if not torch.cuda.is_available():
        raise RuntimeError("Real smoke tests require Colab CUDA; do not run them on local CPU.")
    config = copy.deepcopy(config)
    config["training"]["batch_size"] = batch_size
    device = torch.device("cuda")
    model, criterion, optimizer = components(config, device)
    train_loader, _, _ = _make_loaders(config)
    images, targets = next(iter(train_loader))
    images, targets = images.to(device), targets.to(device)
    scaler = _scaler(device, config["training"]["mixed_precision"])
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    model.train(); optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=config["training"]["mixed_precision"]):
        losses = criterion(model(images), targets)
    scaler.scale(losses["total"]).backward(); scaler.step(optimizer); scaler.update()
    print({"synthetic_or_real_smoke": "real one-step only", "batch_size": batch_size, "seconds": time.perf_counter() - started,
           "main_loss": losses["main"].item(), "aux_loss": losses["aux"].item(), "total_loss": losses["total"].item(),
           "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
           "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2,
           "finite_gradients": all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)})


def overfit(config, steps):
    """Train a fixed four-sample deterministic training subset as a diagnostic only."""
    if not torch.cuda.is_available():
        raise RuntimeError("Overfit diagnostic requires Colab CUDA.")
    device = torch.device("cuda")
    paths, data = config["paths"], config["dataset"]
    dataset = FloodNetDataset(Path(paths["split_manifest_dir"]) / "train.json", build_transforms(False, data["image_size"]),
                              paths["dataset_root"], data["num_classes"])
    loader = DataLoader(Subset(dataset, list(range(min(4, len(dataset))))), batch_size=2, shuffle=False)
    model, criterion, optimizer = components(config, device)
    scheduler = PolynomialLRScheduler(optimizer, total_steps=steps)
    scaler = _scaler(device, config["training"]["mixed_precision"])
    initial = final = None
    for step in range(steps):
        result = train_one_epoch(model, loader, criterion, optimizer, scheduler, device, scaler, config["training"]["mixed_precision"], 10)
        initial = result if initial is None else initial
        final = result
    print({"diagnostic": "fixed training-subset overfit, not generalization", "steps": steps,
           "initial_total_loss": initial["train_total_loss"], "final_total_loss": final["train_total_loss"],
           "initial_foreground_miou": initial["train_foreground_miou"], "final_foreground_miou": final["train_foreground_miou"]})


def main():
    """Choose one explicitly requested verification mode; never launch full training."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--mode", choices=("synthetic", "smoke", "overfit", "pilot"), default="synthetic")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    config = load_yaml(args.config); set_seed(config["project"]["seed"])
    if args.mode == "synthetic": synthetic(config)
    elif args.mode == "smoke": smoke(config, args.batch_size)
    elif args.mode == "overfit": overfit(config, args.steps)
    else:
        pilot = copy.deepcopy(config); pilot["training"]["epochs"] = 2
        run_training(pilot, Path(pilot["paths"]["results_dir"]) / "pspnet_r101_two_epoch_pilot")
        print("Two-epoch pilot complete in separate directory; it is not resumable as the 30-epoch baseline.")


if __name__ == "__main__":
    main()
