"""Colab verification for Phase 2 splitting, preprocessing, and DataLoader code.

Run from the project directory after mounting Google Drive. This script
creates splits only when they do not already exist, then displays one augmented
training sample and one batch. Its prints are measurements from that execution.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import FloodNetDataset, create_dataloader
from src.split_dataset import add_mask_class_metadata, load_and_validate_manifest, save_or_load_splits
from src.transforms import build_transforms

MANIFEST = Path("/content/drive/MyDrive/FloodNet-Project/final_dataset.json")
SPLIT_DIRECTORY = Path("/content/drive/MyDrive/FloodNet-Project/splits")
DATASET_ROOT = Path("/content/drive/MyDrive/FloodNet-Project/archive (1)/FloodNet Challenge - Track 1")
IMAGE_SIZE = (512, 512)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def denormalize(image: torch.Tensor) -> torch.Tensor:
    """Reverse ImageNet normalization for an accurate RGB visualization."""
    return (image.cpu() * STD + MEAN).clamp(0, 1)


def verify_synchronization() -> None:
    """Use a synthetic 512-pixel pattern to assert that geometry stays shared."""
    pattern = torch.arange(512 * 512, dtype=torch.int64).reshape(512, 512) % 10
    synthetic_mask = Image.fromarray(pattern.numpy().astype("uint8"))
    synthetic_image = Image.fromarray((pattern.numpy() * 25).astype("uint8")).convert("RGB")
    transform = build_transforms(training=True, image_size=IMAGE_SIZE, brightness_jitter=0, contrast_jitter=0)
    image, mask = transform(synthetic_image, synthetic_mask)
    recovered_red = (denormalize(image)[0] * 255 / 25).round().to(torch.int64) % 10
    assert torch.equal(recovered_red, mask), "Image and mask geometry are not synchronized."
    print("Synthetic synchronization check: passed")


def main() -> None:
    """Verify saved split invariants and tensor outputs without training a model."""
    samples = load_and_validate_manifest(MANIFEST)
    if any("image" in sample or "mask" in sample for sample in samples):
        raise AssertionError("Split normalization failed: legacy keys remain in normalized records.")
    add_mask_class_metadata(samples, DATASET_ROOT)
    splits, summary = save_or_load_splits(samples, SPLIT_DIRECTORY)
    print("Split summary:")
    for split_name in ("train", "val", "test"):
        print(split_name, summary[split_name])
    print("Leakage limitation:", summary["scene_metadata_limitation"])

    train_transform = build_transforms(training=True, image_size=IMAGE_SIZE)
    train_dataset = FloodNetDataset(SPLIT_DIRECTORY / "train.json", train_transform, DATASET_ROOT)
    image, mask = train_dataset[0]
    print("Single image:", image.shape, image.dtype)
    print("Single mask:", mask.shape, mask.dtype, "unique labels:", torch.unique(mask).tolist())
    loader = create_dataloader(train_dataset, batch_size=4, training=True, num_workers=2, pin_memory=True)
    images, masks = next(iter(loader))
    print("Batch images:", images.shape, images.dtype)
    print("Batch masks:", masks.shape, masks.dtype)
    verify_synchronization()

    # The unaugmented source is intentionally not claimed to align with the
    # augmented tensor. The transformed image and mask share geometry by design.
    first_sample = train_dataset.samples[0]
    original_path = Path(first_sample["image_path"])
    original_path = original_path if original_path.is_absolute() else DATASET_ROOT / original_path
    with Image.open(original_path) as source_image:
        original_image = source_image.convert("RGB").copy()
    figure, axes = plt.subplots(1, 3, figsize=(16, 6))
    axes[0].imshow(original_image)
    axes[0].set_title("Original RGB image")
    axes[1].imshow(denormalize(image).permute(1, 2, 0))
    axes[1].set_title("Transformed training image")
    axes[2].imshow(mask, vmin=0, vmax=9, cmap="tab10")
    axes[2].set_title("Spatially synchronized transformed mask")
    for axis in axes:
        axis.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
