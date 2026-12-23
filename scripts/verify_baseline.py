"""Read-only validation reverification of the archived PSPNet baseline checkpoint."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import FloodNetDataset, create_dataloader
from src.losses import SegmentationCrossEntropyLoss, calculate_class_weights, load_training_class_statistics
from src.metrics import SegmentationMetrics
from src.model import PSPNet
from src.train import _loss_denominator
from src.transforms import build_transforms
from src.utils import json_safe, load_yaml

CLASS_NAMES = ["Background", "Flooded Building", "Non-Flooded Building", "Flooded Road", "Non-Flooded Road", "Water", "Tree", "Vehicle", "Pool", "Grass"]


def build_validation_loader(config):
    """Create deterministic validation-only loader from the archived run configuration."""
    paths, data, training = config["paths"], config["dataset"], config["training"]
    dataset = FloodNetDataset(Path(paths["split_manifest_dir"]) / "val.json", build_transforms(False, data["image_size"]),
                              paths["dataset_root"], data["num_classes"])
    return create_dataloader(dataset, training["batch_size"], False, training["num_workers"], training["pin_memory"])


@torch.inference_mode()
def reevaluate(model, loader, criterion, device):
    """Compute corrected main validation loss and full metrics without any optimizer action."""
    model.eval(); metrics = SegmentationMetrics(10, criterion.ignore_index, device)
    numerator = torch.zeros((), device=device); denominator_total = torch.zeros((), device=device); previews = []
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)["out"]; loss = criterion({"out": logits}, targets)["main"]
        denominator = _loss_denominator(criterion, targets)
        numerator += loss * denominator; denominator_total += denominator
        metrics.update(logits, targets)
        if len(previews) < 3:
            count = min(3 - len(previews), images.shape[0])
            previews.extend((images[index].cpu(), targets[index].cpu(), torch.argmax(logits, 1)[index].cpu()) for index in range(count))
    return float((numerator / denominator_total).item()), metrics.compute(), previews


def save_previews(previews, output_directory):
    """Save read-only validation previews with an explicit ten-class legend."""
    mean, std = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    palette = plt.get_cmap("tab10")
    legend = [plt.Rectangle((0, 0), 1, 1, color=palette(index), label=f"{index}: {name}") for index, name in enumerate(CLASS_NAMES)]
    for index, (image, target, prediction) in enumerate(previews):
        restored = (image * std + mean).clamp(0, 1).permute(1, 2, 0)
        figure, axes = plt.subplots(1, 4, figsize=(18, 4))
        axes[0].imshow(restored); axes[0].set_title("Validation image")
        axes[1].imshow(target, cmap="tab10", vmin=0, vmax=9); axes[1].set_title("Ground truth")
        axes[2].imshow(prediction, cmap="tab10", vmin=0, vmax=9); axes[2].set_title("Prediction")
        axes[3].imshow(restored); axes[3].imshow(prediction, cmap="tab10", vmin=0, vmax=9, alpha=.45); axes[3].set_title("Prediction overlay")
        for axis in axes: axis.axis("off")
        figure.legend(handles=legend, loc="lower center", ncol=5, fontsize=8)
        figure.tight_layout(rect=(0, .1, 1, 1)); figure.savefig(output_directory / f"validation_preview_{index:02d}.png", dpi=150); plt.close(figure)


def main():
    """Load a frozen baseline checkpoint strictly and write separate reverification output."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="/content/drive/MyDrive/FloodNet-Project/results/pspnet_r101_baseline")
    parser.add_argument("--checkpoint", default="/content/drive/MyDrive/FloodNet-Project/checkpoints/pspnet_r101_baseline/best_model.pth")
    parser.add_argument("--output-dir", default="/content/drive/MyDrive/FloodNet-Project/results/baseline_reverification")
    parser.add_argument("--expected-best-epoch", type=int, default=27)
    parser.add_argument("--metric-tolerance", type=float, default=1e-4)
    args = parser.parse_args()
    run_directory, checkpoint_path, output_directory = Path(args.run_dir), Path(args.checkpoint), Path(args.output_dir)
    if output_directory.exists() and any(output_directory.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing reverification output: {output_directory}")
    output_directory.mkdir(parents=True, exist_ok=True)
    config = load_yaml(run_directory / "run_config.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    required = {"model_state_dict", "completed_epoch", "best_epoch", "best_validation_foreground_miou", "configuration", "split_hashes"}
    missing = required - set(checkpoint)
    if missing: raise ValueError(f"Checkpoint lacks expected fields: {sorted(missing)}")
    if checkpoint["best_epoch"] != args.expected_best_epoch:
        raise ValueError(f"Expected archived best epoch {args.expected_best_epoch}, found {checkpoint['best_epoch']}.")
    if checkpoint["completed_epoch"] + 1 != args.expected_best_epoch:
        raise ValueError("best_model.pth state was not saved at the expected best epoch.")
    model_settings, data = config["model"], config["dataset"]
    model = PSPNet(num_classes=data["num_classes"], backbone=model_settings["backbone"], pretrained=False,
                   output_stride=model_settings["output_stride"], pyramid_bins=model_settings["pyramid_bins"],
                   dropout=model_settings["dropout"], auxiliary_head=model_settings["auxiliary_head"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    statistics = load_training_class_statistics(Path(config["paths"]["split_manifest_dir"]) / "training_class_statistics.json", data["num_classes"])
    weights = calculate_class_weights(statistics, config["training"]["class_weight_strategy"], config["training"]["class_weight_epsilon"])
    criterion = SegmentationCrossEntropyLoss(weights.to(device), data["num_classes"], config["training"]["auxiliary_loss_weight"], config["training"]["ignore_index"]).to(device)
    corrected_loss, report, previews = reevaluate(model, build_validation_loader(config), criterion, device)
    print(f"Checkpoint completed epoch: {checkpoint['completed_epoch'] + 1}; saved best epoch: {checkpoint['best_epoch']}")
    print(f"Corrected validation main loss: {corrected_loss:.6f}")
    for index, name in enumerate(CLASS_NAMES):
        print(f"{index:2d} {name:22s} IoU={report['iou'][index].item():.6f} Precision={report['precision'][index].item():.6f} Recall={report['recall'][index].item():.6f} Dice={report['dice'][index].item():.6f}")
    summary = {"checkpoint_completed_epoch": checkpoint["completed_epoch"] + 1, "checkpoint_best_epoch": checkpoint["best_epoch"],
               "corrected_validation_main_loss": corrected_loss, "pixel_accuracy": report["pixel_accuracy"], "mean_iou": report["mean_iou"],
               "foreground_miou": report["foreground_mean_iou"], "flood_critical_miou": report["flood_critical_mean_iou"],
               "class_iou": report["iou"], "precision": report["precision"], "recall": report["recall"], "dice": report["dice"]}
    with (output_directory / "reverification.json").open("w", encoding="utf-8") as file:
        json.dump(json_safe(summary), file, indent=2, allow_nan=False)
    save_previews(previews, output_directory)
    archived = json.loads((run_directory / "history.json").read_text())
    epoch_27 = next((row for row in archived if row.get("epoch") == 27), None)
    if epoch_27:
        for current, archived_key in ((report["foreground_mean_iou"].item(), "val_foreground_miou"), (report["pixel_accuracy"].item(), "val_pixel_accuracy"), (report["flood_critical_mean_iou"].item(), "val_flood_critical_miou")):
            difference = abs(current - epoch_27[archived_key])
            print(f"Compare {archived_key}: difference={difference:.6g}")
            if difference > args.metric_tolerance:
                raise AssertionError(f"{archived_key} differs from Epoch 27 by more than {args.metric_tolerance}.")


if __name__ == "__main__":
    main()
