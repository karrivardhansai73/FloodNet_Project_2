# `utils.py` explained

## Purpose

`utils.py` contains small shared operations that should behave consistently across training and resume: YAML configuration, seeds, RNG state, atomic checkpoints, manifest hashes, history serialization, and optional local caching. It never changes the original FloodNet dataset or Drive split manifests.

`load_yaml` reads the project template and requires a dictionary; `save_yaml` writes the exact resolved configuration for one run. `set_seed(seed, deterministic)` seeds Python `random`, NumPy, PyTorch CPU, and CUDA. Deterministic CuDNN settings make repeated runs easier to compare but can slow GPU kernels; default configuration keeps performance-oriented nondeterminism.

`capture_rng_state` and `restore_rng_state` preserve random generators in a checkpoint. Without this, resumed augmentation/order randomness can differ even when model weights match. `sha256_file` hashes `train.json` and `val.json`; resume rejects different split content rather than silently comparing incompatible data.

`safe_torch_save` writes a temporary neighbour and then calls `os.replace`. If serialization fails, the prior checkpoint remains usable. `json_safe` replaces NaN/Infinity with JSON `null`, converts tensors to ordinary lists, and lets `write_history` create valid `history.json` plus spreadsheet-friendly `history.csv`.

`cache_split_manifest(split_manifest, dataset_root, cache_root)` is optional. It reads source pair paths, checks every file and required byte count against free local disk space, then copies with `shutil.copy2` to `/content` cache storage. It reuses same-size cached files and writes a new local manifest whose paths point to copies. Image IDs, mask files, and split membership remain unchanged. It is not resized preprocessing, so it cannot alter mask IDs or geometry. If cache setup fails, do not enable it; normal Drive files remain the fallback.

## Viva questions

1. Why save a run configuration? To reproduce the exact settings later.
2. Why seed NumPy too? Augmentations/utilities may use it.
3. Why can deterministic GPU mode be slower? It disables some fast nondeterministic kernels.
4. Why hash manifests? To detect split changes before resume.
5. Why atomic checkpoint writing? To avoid replacing a good checkpoint with a partial file.
6. Why save RNG state? To continue stochastic behavior consistently.
7. Why convert NaN to null in JSON? Standard JSON has no portable NaN value.
8. Why store CSV too? It is convenient for spreadsheet inspection.
9. Why cache under `/content`? It is local Colab storage and faster than mounted Drive.
10. Why is cache optional? Local storage is temporary and limited.
11. Does copying data modify Drive data? No, it reads and copies only.
12. Why check disk space? A partial cache should not unexpectedly fill Colab storage.
13. Why retain image IDs? They preserve pair identity and split traceability.
14. Why avoid cached resizing? It could accidentally change verified interpolation semantics.
15. What happens after Colab reset? `/content` cache disappears; Drive data remains.
