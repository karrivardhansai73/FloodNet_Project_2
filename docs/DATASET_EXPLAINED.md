# `dataset.py` explained

## Purpose and connections

`FloodNetDataset` is the bridge from a saved normalized split JSON to PyTorch batches. It uses `FloodNetTransforms` from `transforms.py`; split JSON comes from `split_dataset.py`; a future training module will consume its `DataLoader`. It never writes image, mask, or manifest data. It deliberately consumes only canonical `image_path` and `mask_path`; the splitter performs legacy-key normalization once before permanent split files are saved.

## Imports

`json` parses split files, `Path` resolves local/Drive paths, and `Callable`, `Optional`, `Tuple`, and `Union` document accepted arguments. PyTorch supplies tensors; PIL reads images and reports invalid image formats; and `Dataset`/`DataLoader` are PyTorch’s sample and batch interfaces.

## Class methods

The constructor takes `split_manifest_path`, a two-input `transforms` callable, optional `dataset_root`, and `num_classes` (10). It opens either a plain list or `{ "samples": [...] }`, checks every normalized record has both canonical paths, and fails for missing/empty manifests. `_resolve_path(path_value)` uses `Path.is_absolute()`: absolute Google Drive paths remain unchanged, while a relative path is joined to `dataset_root`. This lets identical split code work whether the manifest stores full Colab paths or paths relative to the FloodNet dataset root.

`__len__()` returns the number of records, letting PyTorch know the epoch length. `__getitem__(index)` checks bounds, opens the photo in RGB mode, copies the mask as raw numerical pixels, applies the transform, then validates output. It returns `(image_tensor, mask_tensor)`. It raises useful errors for missing or unreadable files rather than returning a wrong sample.

`_validate_tensors` requires float32 `[3, H, W]` images and int64 `[H, W]` masks. It verifies matching height/width and computes `torch.unique(mask)`. Every observed value must be from 0 through 9. For instance, `[0, 5, 9]` passes; label 10 stops execution so the loss cannot silently train on a wrong mapping.

`create_dataloader(dataset, batch_size=4, training=False, num_workers=2, pin_memory=True)` constructs batches. Only `training=True` activates shuffle. No `drop_last=True` is set, so validation and test keep their final incomplete batch. With four 512×512 samples, expected shapes are images `[4, 3, 512, 512]`, float32, and masks `[4, 512, 512]`, int64. `pin_memory` can speed CPU-to-GPU transfer; set it false for CPU-only debugging.

## Test and common errors

The verification script creates a dataset, prints one sample’s shape/dtype/unique labels, then retrieves a batch. Those outputs are measured only when the user runs it in Colab. Missing Drive paths raise `FileNotFoundError`; a RGB mask triggers the single-channel transform error; labels beyond 9 identify a wrong mask or class mapping; worker crashes can be diagnosed with `num_workers=0`.

## Viva questions

1. Why inherit `Dataset`? It gives PyTorch indexed sample access.
2. Why convert photographs to RGB? It guarantees three model input channels.
3. Why preserve mask pixels? They are class IDs, not intensities.
4. Why shuffle only training? Random training order helps optimization; fixed evaluation order aids reproducibility.
5. Why validate shapes? A mismatched image/mask would make pixel supervision invalid.
