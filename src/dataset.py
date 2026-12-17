"""PyTorch dataset and DataLoader helpers for saved FloodNet split manifests."""

import json
from pathlib import Path
from typing import Callable, Optional, Tuple, Union

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset


class FloodNetDataset(Dataset):
    """Load approved RGB image/mask pairs described by one split manifest."""

    def __init__(self, split_manifest_path: Union[str, Path], transforms: Callable,
                 dataset_root: Optional[Union[str, Path]] = None, num_classes: int = 10) -> None:
        """Read a split manifest without changing its samples or source data."""
        self.split_manifest_path = Path(split_manifest_path)
        if not self.split_manifest_path.is_file():
            raise FileNotFoundError(f"Split manifest does not exist: {self.split_manifest_path}")
        self.dataset_root = Path(dataset_root) if dataset_root else self.split_manifest_path.parent
        self.transforms, self.num_classes = transforms, num_classes
        with self.split_manifest_path.open("r", encoding="utf-8") as manifest_file:
            document = json.load(manifest_file)
        self.samples = document["samples"] if isinstance(document, dict) and "samples" in document else document
        if not isinstance(self.samples, list) or not self.samples:
            raise ValueError("A split manifest must contain a non-empty list of samples.")
        for index, sample in enumerate(self.samples):
            if not isinstance(sample, dict) or "image_path" not in sample or "mask_path" not in sample:
                raise ValueError(f"Split sample {index} must contain image_path and mask_path.")

    def __len__(self) -> int:
        """Return the number of approved samples in this split."""
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Load, transform, validate, and return one ``(image, mask)`` pair."""
        if not 0 <= index < len(self.samples):
            raise IndexError(f"Sample index {index} is outside 0 to {len(self.samples) - 1}.")
        sample = self.samples[index]
        image_path, mask_path = self._resolve_path(sample["image_path"]), self._resolve_path(sample["mask_path"])
        try:
            with Image.open(image_path) as opened_image:
                image = opened_image.convert("RGB")
            with Image.open(mask_path) as opened_mask:
                mask = opened_mask.copy()
        except FileNotFoundError as error:
            raise FileNotFoundError(f"Missing file for sample {sample.get('image_id', index)}: {error.filename}") from error
        except UnidentifiedImageError as error:
            raise ValueError(f"Unreadable image or mask for sample {sample.get('image_id', index)}.") from error
        image_tensor, mask_tensor = self.transforms(image, mask)
        self._validate_tensors(image_tensor, mask_tensor, sample.get("image_id", str(index)))
        return image_tensor, mask_tensor

    def _resolve_path(self, path_value: str) -> Path:
        """Resolve absolute paths unchanged and relative manifest paths via dataset_root."""
        path = Path(path_value)
        return path if path.is_absolute() else self.dataset_root / path

    def _validate_tensors(self, image: torch.Tensor, mask: torch.Tensor, image_id: str) -> None:
        """Reject malformed transform output and invalid class IDs immediately."""
        if image.ndim != 3 or image.shape[0] != 3 or image.dtype != torch.float32:
            raise ValueError(f"Image {image_id} must be a float32 [3, H, W] tensor; received {tuple(image.shape)} {image.dtype}.")
        if mask.ndim != 2 or mask.dtype != torch.int64:
            raise ValueError(f"Mask {image_id} must be an int64 [H, W] tensor; received {tuple(mask.shape)} {mask.dtype}.")
        if image.shape[1:] != mask.shape:
            raise ValueError(f"Image/mask spatial shapes disagree for {image_id}: {tuple(image.shape)} vs {tuple(mask.shape)}.")
        values = torch.unique(mask)
        if values.numel() and (values.min() < 0 or values.max() >= self.num_classes):
            raise ValueError(f"Mask {image_id} has labels outside 0 to {self.num_classes - 1}: {values.tolist()}")


def create_dataloader(dataset: Dataset, batch_size: int = 4, training: bool = False,
                      num_workers: int = 2, pin_memory: bool = True) -> DataLoader:
    """Construct a DataLoader that shuffles only training samples."""
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be at least 1 and num_workers cannot be negative.")
    return DataLoader(dataset, batch_size=batch_size, shuffle=training, num_workers=num_workers, pin_memory=pin_memory)
