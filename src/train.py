"""Configurable, resumable PSPNet training pipeline; never starts automatically."""

import argparse
import copy
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import Tensor, nn
from torch.optim import SGD, Optimizer
from tqdm.auto import tqdm

from .dataset import FloodNetDataset, create_dataloader
from .losses import SegmentationCrossEntropyLoss, calculate_class_weights, load_training_class_statistics
from .metrics import SegmentationMetrics
from .model import PSPNet
from .transforms import build_transforms
from .utils import (cache_split_manifest, capture_rng_state, json_safe, load_yaml, restore_rng_state,
                    safe_torch_save, save_yaml, set_seed, sha256_file, write_history)


class PolynomialLRScheduler:
    """Step-based polynomial decay scheduler with serializable progress."""

    def __init__(self, optimizer: Optimizer, total_steps: int, power: float = 0.9) -> None:
        """Store initial group learning rates and set step zero to those exact values."""
        if total_steps < 1 or power <= 0:
            raise ValueError("total_steps and power must be positive.")
        self.optimizer, self.total_steps, self.power, self.current_step = optimizer, total_steps, power, 0
        self.initial_lrs = [group["lr"] for group in optimizer.param_groups]

    def get_factor(self, step: Optional[int] = None) -> float:
        """Return ``(1 - step / total_steps) ** power`` clipped to nonnegative range."""
        used_step = self.current_step if step is None else step
        return max(0.0, 1.0 - min(used_step, self.total_steps) / self.total_steps) ** self.power

    def step(self) -> None:
        """Advance after a successful optimizer update, never below zero learning rate."""
        self.current_step = min(self.current_step + 1, self.total_steps)
        factor = self.get_factor()
        for group, initial_lr in zip(self.optimizer.param_groups, self.initial_lrs):
            group["lr"] = initial_lr * factor

    def state_dict(self) -> Dict[str, Any]:
        """Return all state necessary to continue the original decay plan."""
        return {"total_steps": self.total_steps, "power": self.power, "current_step": self.current_step,
                "initial_lrs": self.initial_lrs}

    def load_state_dict(self, state: Mapping[str, Any], allow_total_steps_change: bool = False) -> None:
        """Restore schedule state and reject an accidental changed epoch budget by default."""
        if state["total_steps"] != self.total_steps and not allow_total_steps_change:
            raise ValueError("Checkpoint total_steps differs from current plan; do not silently alter polynomial decay.")
        self.total_steps = int(state["total_steps"])
        self.power, self.current_step = float(state["power"]), int(state["current_step"])
        self.initial_lrs = list(state["initial_lrs"])
        factor = self.get_factor()
        for group, initial_lr in zip(self.optimizer.param_groups, self.initial_lrs):
            group["lr"] = initial_lr * factor


def _autocast(device: torch.device, enabled: bool):
    """Create CUDA autocast only when CUDA mixed precision is actually enabled."""
    return torch.amp.autocast(device_type="cuda", enabled=enabled and device.type == "cuda")


def _scaler(device: torch.device, enabled: bool):
    """Create a CUDA GradScaler while allowing CPU-only synthetic tests."""
    return torch.amp.GradScaler("cuda", enabled=enabled and device.type == "cuda")


def _freeze_backbone_batch_norm(model: nn.Module) -> None:
    """Freeze BatchNorm running statistics while retaining their trainable affine weights."""
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def _loss_denominator(criterion: SegmentationCrossEntropyLoss, targets: Tensor) -> Tensor:
    """Return CrossEntropyLoss mean denominator for exact epoch loss aggregation."""
    valid = targets != criterion.ignore_index
    valid_targets = targets[valid]
    weights = criterion.cross_entropy.weight
    return weights[valid_targets].sum() if weights is not None else valid.sum()


def _metric_values(report: Mapping[str, Any], prefix: str) -> Dict[str, Any]:
    """Convert selected tensor metric outputs to scalar history values and IoU list."""
    return {f"{prefix}_pixel_accuracy": float(report["pixel_accuracy"].item()),
            f"{prefix}_mean_iou": float(report["mean_iou"].item()),
            f"{prefix}_foreground_miou": float(report["foreground_mean_iou"].item()),
            f"{prefix}_flood_critical_miou": float(report["flood_critical_mean_iou"].item()),
            f"{prefix}_mean_dice": float(report["mean_dice"].item()),
            f"{prefix}_foreground_mean_dice": float(report["foreground_mean_dice"].item()),
            f"{prefix}_class_iou": report["iou"].detach().cpu().tolist(),
            f"{prefix}_class_dice": report["dice"].detach().cpu().tolist(),
            f"{prefix}_class_precision": report["precision"].detach().cpu().tolist(),
            f"{prefix}_class_recall": report["recall"].detach().cpu().tolist(),
            f"{prefix}_undefined_iou_classes": report["undefined_iou_classes"]}


SELECTION_METRIC_KEYS = {
    "validation_foreground_miou": "val_foreground_miou",
    "validation_mean_iou": "val_mean_iou",
    "validation_flood_critical_miou": "val_flood_critical_miou",
    "validation_pixel_accuracy": "val_pixel_accuracy",
}


def get_selection_metric(row: Mapping[str, Any], configured_metric: str) -> float:
    """Return the explicitly configured validation metric used for best-model selection."""
    if configured_metric not in SELECTION_METRIC_KEYS:
        raise ValueError(f"Unsupported selection_metric '{configured_metric}'. Choose one of {sorted(SELECTION_METRIC_KEYS)}.")
    value = float(row[SELECTION_METRIC_KEYS[configured_metric]])
    return value


def is_new_best(current_metric: float, best_metric: float) -> bool:
    """Accept only finite improvements, never treating an undefined metric as best."""
    return current_metric == current_metric and current_metric > best_metric


def train_one_epoch(model: nn.Module, loader: Iterable[Tuple[Tensor, Tensor]], criterion: SegmentationCrossEntropyLoss,
                    optimizer: Optimizer, scheduler: PolynomialLRScheduler, device: torch.device,
                    scaler: Any, amp_enabled: bool, num_classes: int = 10, accumulation_steps: int = 1,
                    freeze_backbone_batch_norm: bool = False) -> Dict[str, Any]:
    """Train one epoch, scheduling only successful optimizer updates and accumulating full metrics."""
    if accumulation_steps < 1:
        raise ValueError("accumulation_steps must be at least 1.")
    model.train()
    if freeze_backbone_batch_norm:
        _freeze_backbone_batch_norm(model)
    metrics = SegmentationMetrics(num_classes, criterion.ignore_index, device)
    optimizer.zero_grad(set_to_none=True)
    main_numerator = torch.zeros((), device=device)
    auxiliary_numerator = torch.zeros((), device=device)
    total_numerator = torch.zeros((), device=device)
    denominator_total = torch.zeros((), device=device)
    successful_updates = 0
    has_auxiliary_loss = False
    start = time.perf_counter()
    if not hasattr(loader, "__len__"):
        raise ValueError("Training loader must provide a finite length for gradient-accumulation boundaries.")
    total_batches = len(loader)
    progress = tqdm(loader, desc="train", leave=False)
    for batch_index, (images, targets) in enumerate(progress, start=1):
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        with _autocast(device, amp_enabled):
            outputs = model(images)
            losses = criterion(outputs, targets)
            unscaled_total = losses["total"]
            loss_for_backward = unscaled_total / accumulation_steps
        if not torch.isfinite(unscaled_total):
            raise FloatingPointError("Nonfinite total loss; optimizer update was not attempted.")
        scaler.scale(loss_for_backward).backward()
        denominator = _loss_denominator(criterion, targets)
        main_numerator += losses["main"].detach() * denominator
        if "aux" in losses:
            auxiliary_numerator += losses["aux"].detach() * denominator
            has_auxiliary_loss = True
        total_numerator += unscaled_total.detach() * denominator
        denominator_total += denominator
        metrics.update(outputs["out"].detach(), targets)
        final_group = batch_index % accumulation_steps == 0 or batch_index == total_batches
        if final_group:
            scaler.unscale_(optimizer)
            gradients_finite = all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
            if gradients_finite:
                scaler.step(optimizer)
                scheduler.step()
                successful_updates += 1
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        progress.set_postfix(loss=f"{losses['total'].detach().item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")
    report = metrics.compute()
    elapsed = time.perf_counter() - start
    values = _metric_values(report, "train")
    values.update({"train_main_loss": float((main_numerator / denominator_total).item()),
                   "train_aux_loss": float((auxiliary_numerator / denominator_total).item()) if has_auxiliary_loss else None,
                   "train_total_loss": float((total_numerator / denominator_total).item()),
                   "learning_rate": optimizer.param_groups[0]["lr"], "optimizer_updates": successful_updates,
                   "train_seconds": elapsed})
    return values


@torch.inference_mode()
def validate(model: nn.Module, loader: Iterable[Tuple[Tensor, Tensor]], criterion: SegmentationCrossEntropyLoss,
             device: torch.device, num_classes: int = 10) -> Dict[str, Any]:
    """Evaluate main logits only, without gradients, optimizer steps, or augmentation."""
    model.eval()
    metrics = SegmentationMetrics(num_classes, criterion.ignore_index, device)
    numerator = torch.zeros((), device=device)
    denominator_total = torch.zeros((), device=device)
    for images, targets in tqdm(loader, desc="validation", leave=False):
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        outputs = model(images)
        losses = criterion({"out": outputs["out"]}, targets)
        denominator = _loss_denominator(criterion, targets)
        numerator += losses["main"] * denominator
        denominator_total += denominator
        metrics.update(outputs["out"], targets)
    values = _metric_values(metrics.compute(), "val")
    values["val_main_loss"] = float((numerator / denominator_total).item())
    return values


def plot_history(history: Sequence[Mapping[str, Any]], results_directory: Path) -> None:
    """Save actual loss, mIoU, accuracy, and flood-critical curves after an epoch."""
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    plots = [("loss.png", [("train_main_loss", "train main"), ("val_main_loss", "validation main"),
                             ("train_total_loss", "train total")], "Loss"),
             ("foreground_miou.png", [("train_foreground_miou", "train"), ("val_foreground_miou", "validation")], "Foreground mIoU"),
             ("pixel_accuracy.png", [("train_pixel_accuracy", "train"), ("val_pixel_accuracy", "validation")], "Pixel accuracy"),
             ("flood_critical_miou.png", [("train_flood_critical_miou", "train"), ("val_flood_critical_miou", "validation")], "Flood-critical mIoU")]
    for filename, series, ylabel in plots:
        figure, axis = plt.subplots(figsize=(7, 4))
        for key, label in series:
            axis.plot(epochs, [row.get(key, float("nan")) for row in history], marker="o", label=label)
        axis.set(xlabel="Epoch", ylabel=ylabel, title=ylabel)
        axis.legend()
        figure.tight_layout()
        figure.savefig(results_directory / filename, dpi=150)
        plt.close(figure)


def plot_validation_class_iou(class_iou: Sequence[float], epoch: int, results_directory: Path) -> None:
    """Save validation class-wise IoU bars, leaving undefined values visually empty."""
    values = [float("nan") if value is None else value for value in class_iou]
    figure, axis = plt.subplots(figsize=(9, 4))
    axis.bar(range(len(values)), values)
    axis.set(xlabel="Class ID", ylabel="IoU", title=f"Validation class-wise IoU, epoch {epoch}", ylim=(0, 1))
    figure.tight_layout()
    figure.savefig(results_directory / "validation_class_iou.png", dpi=150)
    plt.close(figure)


@torch.inference_mode()
def save_validation_previews(model: nn.Module, loader: Iterable[Tuple[Tensor, Tensor]], device: torch.device,
                             results_directory: Path, epoch: int, maximum_samples: int = 3) -> None:
    """Save fixed-order validation image/ground-truth/prediction/overlay previews."""
    model.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    palette = plt.get_cmap("tab10")
    saved = 0
    preview_directory = results_directory / "previews"
    preview_directory.mkdir(parents=True, exist_ok=True)
    for images, targets in loader:
        predictions = torch.argmax(model(images.to(device))["out"], dim=1).cpu()
        for image, target, prediction in zip(images, targets, predictions):
            if saved >= maximum_samples:
                return
            restored = (image.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0)
            figure, axes = plt.subplots(1, 4, figsize=(16, 4))
            axes[0].imshow(restored); axes[0].set_title("Image")
            axes[1].imshow(target, cmap="tab10", vmin=0, vmax=9); axes[1].set_title("Ground truth")
            axes[2].imshow(prediction, cmap="tab10", vmin=0, vmax=9); axes[2].set_title("Prediction")
            axes[3].imshow(restored); axes[3].imshow(prediction, cmap="tab10", vmin=0, vmax=9, alpha=0.45); axes[3].set_title("Prediction overlay")
            for axis in axes: axis.axis("off")
            figure.tight_layout(); figure.savefig(preview_directory / f"epoch_{epoch:03d}_sample_{saved:02d}.png", dpi=150); plt.close(figure)
            saved += 1


def build_checkpoint(model: nn.Module, optimizer: Optimizer, scheduler: PolynomialLRScheduler, scaler: Any,
                     completed_epoch: int, best_metric: float, best_epoch: int, history: List[Dict[str, Any]],
                     configuration: Mapping[str, Any], split_hashes: Mapping[str, str]) -> Dict[str, Any]:
    """Collect complete model/optimizer/schedule/RNG state for a safe resume."""
    return {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "scaler_state_dict": scaler.state_dict(),
            "completed_epoch": completed_epoch, "global_optimizer_step": scheduler.current_step,
            "best_selection_metric_value": best_metric, "best_epoch": best_epoch, "history": history,
            "configuration": dict(configuration), "split_hashes": dict(split_hashes), "rng_state": capture_rng_state()}


def load_checkpoint(path: Path, model: nn.Module, optimizer: Optimizer, scheduler: PolynomialLRScheduler,
                    scaler: Any, split_hashes: Mapping[str, str], map_location: torch.device,
                    expected_configuration: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Restore a full checkpoint only after split and scheduler compatibility checks."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if checkpoint.get("split_hashes") != dict(split_hashes):
        raise ValueError("Checkpoint split-manifest hashes do not match current train/validation manifests.")
    if expected_configuration is not None:
        saved = checkpoint.get("configuration", {})
        if saved.get("model") != expected_configuration.get("model") or saved.get("dataset", {}).get("class_names") != expected_configuration.get("dataset", {}).get("class_names"):
            raise ValueError("Checkpoint architecture or class mapping differs from the current configuration.")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    scaler.load_state_dict(checkpoint["scaler_state_dict"])
    restore_rng_state(checkpoint["rng_state"])
    return checkpoint


def _make_loaders(config: Mapping[str, Any], use_cache: bool = False, cache_root: Optional[Path] = None):
    """Create train/validation loaders from existing persistent manifests, never test data."""
    paths, data, training = config["paths"], config["dataset"], config["training"]
    split_directory, dataset_root = Path(paths["split_manifest_dir"]), Path(paths["dataset_root"])
    train_manifest, validation_manifest = split_directory / "train.json", split_directory / "val.json"
    for path in (train_manifest, validation_manifest, split_directory / "training_class_statistics.json"):
        if not path.is_file():
            raise FileNotFoundError(f"Required persistent training file is missing: {path}")
    if use_cache:
        if cache_root is None:
            raise ValueError("cache_root is required when local caching is enabled.")
        train_manifest = cache_split_manifest(train_manifest, dataset_root, cache_root)
        validation_manifest = cache_split_manifest(validation_manifest, dataset_root, cache_root)
    image_size = data["image_size"]
    train_set = FloodNetDataset(train_manifest, build_transforms(True, image_size,
        horizontal_flip_probability=data["horizontal_flip_probability"], vertical_flip_probability=data["vertical_flip_probability"],
        brightness_jitter=data["brightness_jitter"], contrast_jitter=data["contrast_jitter"]), dataset_root, data["num_classes"])
    val_set = FloodNetDataset(validation_manifest, build_transforms(False, image_size), dataset_root, data["num_classes"])
    return (create_dataloader(train_set, training["batch_size"], True, training["num_workers"], training["pin_memory"]),
            create_dataloader(val_set, training["batch_size"], False, training["num_workers"], training["pin_memory"]),
            {"train": sha256_file(split_directory / "train.json"), "val": sha256_file(split_directory / "val.json")})


def build_optimizer(model: nn.Module, training_config: Mapping[str, Any]) -> Optimizer:
    """Build SGD with common LR by default or explicit backbone/head groups when configured."""
    backbone_lr, head_lr = training_config.get("backbone_learning_rate"), training_config.get("head_learning_rate")
    common = dict(momentum=training_config["momentum"], weight_decay=training_config["weight_decay"])
    if backbone_lr is None and head_lr is None:
        return SGD((parameter for parameter in model.parameters() if parameter.requires_grad), lr=training_config["learning_rate"], **common)
    if backbone_lr is None or head_lr is None:
        raise ValueError("Set both backbone_learning_rate and head_learning_rate, or leave both null.")
    backbone_parameters = [parameter for parameter in model.backbone.parameters() if parameter.requires_grad]
    head_parameters = [parameter for name, parameter in model.named_parameters() if not name.startswith("backbone.") and parameter.requires_grad]
    return SGD([{"params": backbone_parameters, "lr": backbone_lr}, {"params": head_parameters, "lr": head_lr}], **common)


def run_training(config: Dict[str, Any], run_directory: Path, resume_path: Optional[Path] = None,
                 use_cache: bool = False, cache_root: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Run explicit train/validation epochs and persist resumable Drive artifacts."""
    training, model_config, paths = config["training"], config["model"], config["paths"]
    set_seed(config["project"]["seed"], training.get("deterministic", False))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, split_hashes = _make_loaders(config, use_cache, cache_root)
    print(f"Device={device}; train samples={len(train_loader.dataset)}; validation samples={len(val_loader.dataset)}")
    statistics = load_training_class_statistics(Path(paths["split_manifest_dir"]) / "training_class_statistics.json", config["dataset"]["num_classes"])
    weights = calculate_class_weights(statistics, training["class_weight_strategy"], training["class_weight_epsilon"])
    model = PSPNet(num_classes=config["dataset"]["num_classes"], backbone=model_config["backbone"], pretrained=model_config["pretrained"],
                   output_stride=model_config["output_stride"], pyramid_bins=model_config["pyramid_bins"], dropout=model_config["dropout"],
                   auxiliary_head=model_config["auxiliary_head"]).to(device)
    criterion = SegmentationCrossEntropyLoss(weights.to(device), config["dataset"]["num_classes"], training["auxiliary_loss_weight"], training["ignore_index"]).to(device)
    optimizer = build_optimizer(model, training)
    updates_per_epoch = (len(train_loader) + training["gradient_accumulation_steps"] - 1) // training["gradient_accumulation_steps"]
    scheduler = PolynomialLRScheduler(optimizer, training["epochs"] * updates_per_epoch, training["polynomial_power"])
    scaler = _scaler(device, training["mixed_precision"])
    run_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_directory = Path(paths["checkpoint_dir"]) / run_directory.name
    checkpoint_directory.mkdir(parents=True, exist_ok=True)
    save_yaml(config, run_directory / "run_config.yaml")
    start_epoch, best_metric, best_epoch, history = 0, float("-inf"), -1, []
    if resume_path:
        checkpoint = load_checkpoint(resume_path, model, optimizer, scheduler, scaler, split_hashes, device, config)
        start_epoch, best_metric, best_epoch, history = checkpoint["completed_epoch"] + 1, checkpoint.get("best_selection_metric_value", checkpoint.get("best_validation_foreground_miou")), checkpoint["best_epoch"], checkpoint["history"]
    for epoch in range(start_epoch, training["epochs"]):
        epoch_start = time.perf_counter()
        train_values = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, device, scaler, training["mixed_precision"],
                                       config["dataset"]["num_classes"], training["gradient_accumulation_steps"], training["freeze_backbone_batch_norm"])
        val_values = validate(model, val_loader, criterion, device, config["dataset"]["num_classes"])
        row = {"epoch": epoch + 1, **train_values, **val_values, "epoch_seconds": time.perf_counter() - epoch_start,
               "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None}
        history.append(row)
        metric = get_selection_metric(row, training["selection_metric"])
        if is_new_best(metric, best_metric):
            best_metric, best_epoch = metric, epoch + 1
            checkpoint = build_checkpoint(model, optimizer, scheduler, scaler, epoch, best_metric, best_epoch, history, config, split_hashes)
            checkpoint["selection_metric"] = training["selection_metric"]
            safe_torch_save(checkpoint, checkpoint_directory / "best_model.pth")
        last_checkpoint = build_checkpoint(model, optimizer, scheduler, scaler, epoch, best_metric, best_epoch, history, config, split_hashes)
        last_checkpoint["selection_metric"] = training["selection_metric"]
        safe_torch_save(last_checkpoint, checkpoint_directory / "last_checkpoint.pth")
        write_history(history, run_directory)
        best_row = next((item for item in history if item["epoch"] == best_epoch), None)
        with (run_directory / "best_validation_summary.json").open("w", encoding="utf-8") as file:
            json.dump(json_safe({"best_epoch": best_epoch, "best_validation_foreground_miou": best_metric, "epoch_record": best_row}), file, indent=2, allow_nan=False)
        plot_history(history, run_directory)
        plot_validation_class_iou(row["val_class_iou"], epoch + 1, run_directory)
        if training.get("save_validation_previews", True):
            save_validation_previews(model, val_loader, device, run_directory, epoch + 1, training.get("preview_samples", 3))
        average_seconds = sum(item["epoch_seconds"] for item in history) / len(history)
        remaining_seconds = average_seconds * (training["epochs"] - epoch - 1)
        memory = row["gpu_peak_allocated_mib"]
        print(f"Epoch {epoch + 1}/{training['epochs']}: {training['selection_metric']}={metric}, best epoch={best_epoch}, "
              f"epoch_seconds={row['epoch_seconds']:.1f}, ETA_seconds={remaining_seconds:.1f}, GPU_peak_MiB={memory}")
    return history


def main() -> None:
    """Parse explicit overrides; this function runs only when invoked as a module/script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--run-dir")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--amp", choices=("true", "false"))
    parser.add_argument("--resume")
    parser.add_argument("--cache-root")
    args = parser.parse_args()
    config = load_yaml(args.config)
    for argument, key in ((args.batch_size, "batch_size"), (args.epochs, "epochs"), (args.workers, "num_workers")):
        if argument is not None:
            config["training"][key] = argument
    if args.amp is not None:
        config["training"]["mixed_precision"] = args.amp == "true"
    default_run = Path(config["paths"]["results_dir"]) / "pspnet_r101_baseline"
    cache_enabled = args.cache_root is not None or config["training"].get("local_cache_enabled", False)
    configured_cache = args.cache_root or config["training"].get("local_cache_root")
    run_training(config, Path(args.run_dir) if args.run_dir else default_run, Path(args.resume) if args.resume else None,
                 use_cache=cache_enabled, cache_root=Path(configured_cache) if cache_enabled else None)


if __name__ == "__main__":
    main()
