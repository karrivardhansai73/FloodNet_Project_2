# `split_dataset.py` explained

## Purpose and connection

This module turns the approved `final_dataset.json` into permanent `train.json`, `val.json`, and `test.json` files. It is the gatekeeper between annotation approval and later data loading: `dataset.py` reads the saved split files rather than making a fresh random split every run.

## Imports and data contract

`argparse` reads the Colab command; `json` reads/writes manifests; `random.Random(42)` makes decisions repeatable; `Counter` and `defaultdict` count categories and groups; `Path` handles Drive paths; `numpy` computes totals and checks split ratios; and PIL reads masks without modifying them. An approved record may use legacy `image`, `mask`, `category` keys or canonical `image_id`, `image_path`, `mask_path`, `category` keys. Optional `scene_group_id` identifies overlap groups. Optional `class_presence` is a list such as `[0, 3, 5]`.

## Main functions

`load_and_validate_manifest(manifest_path)` opens the original JSON read-only and returns a list of checked, normalized dictionaries. `_normalise_sample_keys(raw_sample, position)` maps legacy `image` to `image_path` and `mask` to `mask_path` in memory, then removes those legacy aliases from the returned dictionary. If both spellings appear but disagree, it raises an error rather than guessing. `image_id` comes from the supplied value or `Path(image_path).stem`: for `/content/.../6704.jpg`, the stem is `6704`. It rejects missing fields, duplicate IDs, unsupported categories, and invalid class IDs. It also inserts documented candidate groups for 6614/6615/6618 and 6703–6707 if explicit metadata is absent. Those are safeguards, not evidence that other images are independent.

Paths are not rewritten. An absolute Colab path such as `/content/drive/MyDrive/FloodNet-Project/.../6704.jpg` remains absolute. A relative path such as `Train/Labeled/Flooded/image/6704.jpg` is joined to the supplied `dataset_root` only when a file must be opened. The original `final_dataset.json` is never overwritten; only new canonical split files are written to the configured `splits/` directory.

`add_mask_class_metadata(samples, dataset_root)` opens only approved masks that lack `class_presence`. `np.unique(mask, return_counts=True)` returns both present labels and their pixel counts. For example, `[0, 0, 5]` produces label 0 count 2 and label 5 count 1. Those counts make the later training-only frequency report possible.

`create_group_aware_splits(samples, seed, ratios)` first collects each whole `scene_group_id`. It uses a local seeded generator, then assigns rare-class groups before common groups. Its score favours the split furthest below its target size and category target. An 80:10:10 target for 398 samples is approximately 318, 40, and 40; intact groups can make exact counts impossible. Grouping matters more than exact percentages because splitting overlapping photographs leaks nearly identical ground locations into evaluation.

`split_summary(splits)` verifies no image ID or group is owned twice and reports sample counts, category counts, present classes, pixel counts, and an explicit spatial-metadata limitation. `_frequencies` divides only training class counts by the training pixel total. For 20 water pixels in 100 training pixels, water frequency is `20 / 100 = 0.2`; validation and test pixels never participate.

`save_or_load_splits(...)` is intentionally persistent. When all three files exist, it loads them. When only some exist, it raises an error. A new split requires an explicit `overwrite=True`/`--overwrite`; this avoids silent experiment drift. It stops if the training split lacks any class 0–9, since the requirement is to train every class.

`main()` maps `--manifest`, `--output-dir`, `--dataset-root`, and `--overwrite` to those functions.

## Stratification, imbalance, and limitations

Category balancing keeps Flooded and Non-Flooded samples represented. Rare pixel classes are surfaced earlier through `class_presence`, but group constraints mean perfect multi-label stratification is not guaranteed. A seed means the same manifest and grouping produce the same split. It does not solve unknown geographical overlap: without complete scene metadata, random group assignment can still leak scenes. Inspect and improve `scene_group_id` before trusting final metrics.

## Common errors and test

Missing files cause `FileNotFoundError`; duplicate IDs and unsupported labels cause `ValueError`; partially existing split files require intentional cleanup or `--overwrite`. `tests/test_manifest_formats.py` creates temporary JSON for both supported schemas: legacy absolute `image`/`mask` paths and canonical relative `image_path`/`mask_path` paths. It checks canonical keys, filename-stem IDs, and preservation of explicit groups. These are synthetic structural tests, not FloodNet measurements.

## Viva questions

1. Why save splits? To make experiments comparable.
2. Why group scenes? Overlapping images can inflate validation scores through leakage.
3. Why seed 42? It makes pseudorandom choices repeatable.
4. Why not use test counts for weights? That leaks evaluation information into training.
5. Why can ratios be approximate? Whole scene groups must not be broken apart.
