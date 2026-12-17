"""Create persistent, group-aware internal splits from an approved FloodNet manifest.

The algorithm is reproducible and reduces known leakage risks, but it cannot
prove spatial independence when comprehensive scene metadata is unavailable.
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

SPLIT_NAMES = ("train", "val", "test")
KNOWN_CANDIDATE_GROUPS = {
    "6614": "candidate_scene_6614_6615_6618", "6615": "candidate_scene_6614_6615_6618",
    "6618": "candidate_scene_6614_6615_6618", "6703": "candidate_scene_6703_6707",
    "6704": "candidate_scene_6703_6707", "6705": "candidate_scene_6703_6707",
    "6706": "candidate_scene_6703_6707", "6707": "candidate_scene_6703_6707",
}


def load_and_validate_manifest(manifest_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load either supported schema and return canonical split-manifest records.

    Accepted records use either ``image``/``mask``/``category`` or
    ``image_id``/``image_path``/``mask_path``/``category``. This function reads
    only; it never changes the approved source manifest.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Approved manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as file:
        document = json.load(file)
    samples = document.get("samples") if isinstance(document, dict) else document
    if not isinstance(samples, list) or not samples:
        raise ValueError("The manifest must be a non-empty list or an object containing a 'samples' list.")
    validated, image_ids = [], set()
    for position, raw_sample in enumerate(samples):
        if not isinstance(raw_sample, dict):
            raise ValueError(f"Manifest entry {position} is not an object.")
        sample = _normalise_sample_keys(raw_sample, position)
        image_id = str(sample.get("image_id") or Path(sample["image_path"]).stem)
        if image_id in image_ids:
            raise ValueError(f"Duplicate image_id detected: {image_id}")
        category = str(sample["category"]).strip().lower().replace("_", "-")
        if category not in {"flooded", "non-flooded", "nonflooded"}:
            raise ValueError(f"Sample {image_id} has category '{sample['category']}', expected Flooded or Non-Flooded.")
        sample["image_id"] = image_id
        sample["category"] = "Flooded" if category == "flooded" else "Non-Flooded"
        sample["scene_group_id"] = str(sample.get("scene_group_id") or KNOWN_CANDIDATE_GROUPS.get(image_id, image_id))
        sample["class_presence"] = _normalise_class_presence(sample.get("class_presence"), image_id)
        image_ids.add(image_id)
        validated.append(sample)
    return validated


def _normalise_sample_keys(raw_sample: Dict[str, Any], position: int) -> Dict[str, Any]:
    """Map legacy ``image``/``mask`` keys to canonical path keys in memory.

    When both spellings are supplied, their values must agree. Canonical split
    manifests always contain ``image_path`` and ``mask_path`` so downstream
    dataset loading does not need to understand the legacy schema.
    """
    sample = dict(raw_sample)
    image_path = sample.get("image_path", sample.get("image"))
    mask_path = sample.get("mask_path", sample.get("mask"))
    if sample.get("image_path") and sample.get("image") and sample["image_path"] != sample["image"]:
        raise ValueError(f"Manifest entry {position} has conflicting image and image_path values.")
    if sample.get("mask_path") and sample.get("mask") and sample["mask_path"] != sample["mask"]:
        raise ValueError(f"Manifest entry {position} has conflicting mask and mask_path values.")
    if not image_path or not mask_path or not sample.get("category"):
        raise ValueError(f"Manifest entry {position} needs image/image_path, mask/mask_path, and category.")
    sample["image_path"] = str(image_path)
    sample["mask_path"] = str(mask_path)
    sample.pop("image", None)
    sample.pop("mask", None)
    return sample


def _normalise_class_presence(value: Any, image_id: str) -> List[int]:
    """Validate optional manifest class metadata without inventing pixel labels."""
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(class_id, int) or not 0 <= class_id <= 9 for class_id in value):
        raise ValueError(f"class_presence for {image_id} must be a list of class IDs from 0 to 9.")
    return sorted(set(value))


def add_mask_class_metadata(samples: List[Dict[str, Any]], dataset_root: Optional[Union[str, Path]] = None) -> None:
    """Read approved masks only when class metadata is absent; never edit source files."""
    root = Path(dataset_root) if dataset_root else None
    for sample in samples:
        if sample["class_presence"]:
            continue
        path = Path(sample["mask_path"])
        path = path if path.is_absolute() else (root / path if root else path)
        if not path.is_file():
            raise FileNotFoundError(f"Cannot calculate class coverage: mask not found for {sample['image_id']}: {path}")
        with Image.open(path) as opened_mask:
            values, counts = np.unique(np.asarray(opened_mask), return_counts=True)
        if values.ndim != 1 or any(value < 0 or value > 9 for value in values):
            raise ValueError(f"Mask {path} has class IDs outside 0 to 9.")
        sample["class_presence"] = [int(value) for value in values]
        sample["class_pixel_counts"] = {str(int(value)): int(count) for value, count in zip(values, counts)}


def create_group_aware_splits(samples: Sequence[Dict[str, Any]], seed: int = 42,
                              ratios: Sequence[float] = (0.8, 0.1, 0.1)) -> Dict[str, List[Dict[str, Any]]]:
    """Assign whole scene groups using category and rare-class-aware greedy balancing."""
    if len(ratios) != 3 or not np.isclose(sum(ratios), 1.0):
        raise ValueError("ratios must be three values that sum to 1.0.")
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        groups[sample["scene_group_id"]].append(sample)
    rng = random.Random(seed)
    grouped = list(groups.items())
    rng.shuffle(grouped)
    global_class_counts = Counter(class_id for sample in samples for class_id in sample["class_presence"])
    # Place groups containing rarer classes first, then balance category counts and size.
    grouped.sort(key=lambda item: min((global_class_counts[class_id] for sample in item[1] for class_id in sample["class_presence"]), default=10**9))
    targets = {name: len(samples) * ratio for name, ratio in zip(SPLIT_NAMES, ratios)}
    result = {name: [] for name in SPLIT_NAMES}
    category_counts = {name: Counter() for name in SPLIT_NAMES}
    total_categories = Counter(sample["category"] for sample in samples)
    for _, group_samples in grouped:
        group_categories = Counter(sample["category"] for sample in group_samples)
        best_split = min(SPLIT_NAMES, key=lambda name: (
            len(result[name]) / max(targets[name], 1),
            sum((category_counts[name][category] + group_categories[category]) /
                max(total_categories[category] * ratios[SPLIT_NAMES.index(name)], 1)
                for category in group_categories),
            len(result[name]), name))
        result[best_split].extend(group_samples)
        category_counts[best_split].update(group_categories)
    return result


def split_summary(splits: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Calculate sample/category/class coverage and overlap checks for reporting."""
    summary: Dict[str, Any] = {"scene_metadata_limitation": "Only explicit scene_group_id values and documented candidate groups are protected. Unknown spatial overlap can still leak across random groups."}
    all_ids, group_owner = set(), {}
    for split_name, samples in splits.items():
        ids = [sample["image_id"] for sample in samples]
        groups = {sample["scene_group_id"] for sample in samples}
        duplicate_ids = set(ids) & all_ids
        if duplicate_ids:
            raise ValueError(f"Image IDs appear in multiple splits: {sorted(duplicate_ids)}")
        all_ids.update(ids)
        for group in groups:
            if group in group_owner:
                raise ValueError(f"Scene group {group} appears in both {group_owner[group]} and {split_name}.")
            group_owner[group] = split_name
        pixel_counts = Counter()
        for sample in samples:
            pixel_counts.update({int(key): int(value) for key, value in sample.get("class_pixel_counts", {}).items()})
        summary[split_name] = {
            "samples": len(samples), "category_counts": dict(Counter(sample["category"] for sample in samples)),
            "class_presence": sorted(set(class_id for sample in samples for class_id in sample["class_presence"])),
            "class_pixel_counts": {str(key): pixel_counts[key] for key in range(10)}, "scene_groups": len(groups),
        }
    summary["training_class_pixel_frequencies"] = _frequencies(summary["train"]["class_pixel_counts"])
    return summary


def _frequencies(pixel_counts: Dict[str, int]) -> Dict[str, float]:
    """Convert training-only pixel counts to fractions; return zeros if unavailable."""
    total = sum(pixel_counts.values())
    return {str(class_id): (pixel_counts.get(str(class_id), 0) / total if total else 0.0) for class_id in range(10)}


def save_or_load_splits(samples: List[Dict[str, Any]], output_directory: Union[str, Path], seed: int = 42,
                        ratios: Sequence[float] = (0.8, 0.1, 0.1), overwrite: bool = False) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Persist split JSON files once; load existing ones unless overwrite is explicit."""
    output_directory = Path(output_directory)
    paths = {name: output_directory / f"{name}.json" for name in SPLIT_NAMES}
    if all(path.is_file() for path in paths.values()) and not overwrite:
        splits = {name: load_and_validate_manifest(path) for name, path in paths.items()}
        return splits, split_summary(splits)
    if any(path.exists() for path in paths.values()) and not overwrite:
        raise FileExistsError("Some split files already exist. Refusing to silently regenerate; use overwrite=True deliberately.")
    splits = create_group_aware_splits(samples, seed, ratios)
    summary = split_summary(splits)
    if set(summary["train"]["class_presence"]) != set(range(10)):
        raise ValueError("Training split does not cover every class 0 to 9; inspect approved samples or grouping metadata.")
    output_directory.mkdir(parents=True, exist_ok=True)
    for name, path in paths.items():
        with path.open("w", encoding="utf-8") as file:
            json.dump({"split": name, "samples": splits[name]}, file, indent=2)
    with (output_directory / "split_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    with (output_directory / "training_class_statistics.json").open("w", encoding="utf-8") as file:
        json.dump({"pixel_counts": summary["train"]["class_pixel_counts"], "pixel_frequencies": summary["training_class_pixel_frequencies"]}, file, indent=2)
    return splits, summary


def main() -> None:
    """Provide an explicit Colab command-line entry point for split creation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    samples = load_and_validate_manifest(args.manifest)
    add_mask_class_metadata(samples, args.dataset_root)
    _, summary = save_or_load_splits(samples, args.output_dir, overwrite=args.overwrite)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
