"""Reproducibility, safe persistence, caching, and result helpers for training."""

import csv
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import numpy as np
import torch
import yaml


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    """Read a YAML configuration object and reject non-mapping documents."""
    with Path(path).open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")
    return data


def save_yaml(data: Mapping[str, Any], path: Union[str, Path]) -> None:
    """Safely write an actual run configuration without mutating the template."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(dict(data), file, sort_keys=False)


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch; optionally favour reproducibility over speed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def capture_rng_state() -> Dict[str, Any]:
    """Capture random states needed for a reproducible checkpoint resume."""
    state: Dict[str, Any] = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore RNG state when present in a checkpoint produced by this project."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def sha256_file(path: Union[str, Path]) -> str:
    """Return a content hash for split-compatibility checks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_torch_save(payload: Mapping[str, Any], path: Union[str, Path]) -> None:
    """Save through a temporary neighbour, preserving the prior checkpoint on failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(dict(payload), temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink(missing_ok=True)


def json_safe(value: Any) -> Any:
    """Recursively convert tensors and nonfinite floats to JSON-safe values/None."""
    if isinstance(value, torch.Tensor):
        return json_safe(value.detach().cpu().tolist())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def write_history(history: Sequence[Mapping[str, Any]], directory: Union[str, Path]) -> None:
    """Persist history as JSON and CSV, representing undefined numeric metrics as blank/None."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    safe_history = [json_safe(row) for row in history]
    with (directory / "history.json").open("w", encoding="utf-8") as file:
        json.dump(safe_history, file, indent=2, allow_nan=False)
    keys = sorted({key for row in safe_history for key in row})
    with (directory / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(safe_history)


def cache_split_manifest(split_manifest: Union[str, Path], dataset_root: Union[str, Path],
                         cache_root: Union[str, Path]) -> Path:
    """Copy one split's source pairs to local storage and return a cached manifest.

    Original files and split JSON are read-only. Existing cache entries with the
    same byte size are reused; insufficient local free space raises an error.
    """
    split_manifest, dataset_root, cache_root = Path(split_manifest), Path(dataset_root), Path(cache_root)
    with split_manifest.open("r", encoding="utf-8") as file:
        document = json.load(file)
    samples = document["samples"] if isinstance(document, dict) else document
    if not isinstance(samples, list):
        raise ValueError("Split manifest must contain a samples list.")
    split_name = split_manifest.stem
    target_dir, target_images, target_masks = cache_root / split_name, cache_root / split_name / "images", cache_root / split_name / "masks"
    cached_manifest = target_dir / f"{split_name}.json"
    source_pairs = []
    required_bytes = 0
    for sample in samples:
        image, mask = Path(sample["image_path"]), Path(sample["mask_path"])
        image = image if image.is_absolute() else dataset_root / image
        mask = mask if mask.is_absolute() else dataset_root / mask
        if not image.is_file() or not mask.is_file():
            raise FileNotFoundError(f"Cannot cache missing pair: {image}, {mask}")
        source_pairs.append((sample, image, mask))
        required_bytes += image.stat().st_size + mask.stat().st_size
    free_bytes = shutil.disk_usage(cache_root.parent if cache_root.parent.exists() else "/content").free
    if free_bytes < required_bytes:
        raise OSError(f"Insufficient cache disk space: need {required_bytes}, have {free_bytes} bytes.")
    target_images.mkdir(parents=True, exist_ok=True)
    target_masks.mkdir(parents=True, exist_ok=True)
    cached_samples = []
    for sample, image, mask in source_pairs:
        identifier = str(sample["image_id"])
        cached_image, cached_mask = target_images / f"{identifier}{image.suffix}", target_masks / f"{identifier}{mask.suffix}"
        if not cached_image.is_file() or cached_image.stat().st_size != image.stat().st_size:
            shutil.copy2(image, cached_image)
        if not cached_mask.is_file() or cached_mask.stat().st_size != mask.stat().st_size:
            shutil.copy2(mask, cached_mask)
        cached_sample = dict(sample)
        cached_sample["image_path"], cached_sample["mask_path"] = str(cached_image), str(cached_mask)
        cached_samples.append(cached_sample)
    with cached_manifest.open("w", encoding="utf-8") as file:
        json.dump({"split": split_name, "samples": cached_samples}, file, indent=2)
    return cached_manifest
