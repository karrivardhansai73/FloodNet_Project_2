# `transforms.py` explained

## Purpose, imports, and outputs

`FloodNetTransforms` receives a PIL RGB image and a PIL single-channel class-ID mask and returns an image tensor `[3, 512, 512]` of `torch.float32` plus a mask `[512, 512]` of `torch.int64`. `random` supplies augmentation choices; typing documents parameter types; NumPy converts mask pixels without changing IDs; PyTorch holds tensors; PIL provides colour enhancement; and torchvision functional operations resize, flip, rotate, tensorize, and normalize.

This module does not inspect manifest dictionary keys or filesystem paths. `split_dataset.py` normalizes either approved manifest schema into canonical `image_path` and `mask_path`, then `dataset.py` resolves absolute or dataset-root-relative paths before passing opened PIL objects here. Keeping path handling outside transformations makes the image/mask mathematics independent of Google Drive layout.

## Constructor parameters

`image_size` is `(height, width)`; `training` enables randomness; each flip probability defaults to 0.5; brightness/contrast jitter of 0.1 selects factors from 0.9 to 1.1; `mean` and `std` are ImageNet RGB values; and `random_generator` permits a predictable generator in tests. Invalid sizes, probabilities, and negative jitter produce clear `ValueError`s.

## Processing mathematics

`__call__` first resizes RGB with bilinear interpolation and masks with nearest-neighbor interpolation. Bilinear output is a distance-weighted average of nearby RGB pixels, making photos smooth. Nearest neighbor copies one label, so a road label 3 never becomes an invalid fractional label such as 2.4. Image and mask are resized to the same 512×512 coordinate grid, including approved source-size mismatches; this changes neither original file.

During training, `_apply_geometric_augmentations` samples each flip and one angle from 0, 90, 180, or 270 exactly once, then applies that choice to both objects. Thus a building at coordinate `(x, y)` moves identically in both. `_apply_colour_augmentations` changes only RGB brightness/contrast; applying it to a mask would corrupt class IDs.

`to_tensor` changes RGB values from `[0, 255]` to `[0, 1]`. Pixel value 128 becomes `128 / 255 ≈ 0.502`. Normalization is channelwise: `x_normalized = (x - mean) / std`. A red value 0.502 becomes `(0.502 - 0.485) / 0.229 ≈ 0.074`. It matches ImageNet pretrained-backbone expectations. Mask conversion uses NumPy then `.long()` and deliberately performs neither division nor normalization.

`build_transforms(training, image_size, **kwargs)` is a short readable factory for a training transform or deterministic validation/test transform. With `training=False`, no random functions are called.

## Why each operation matters

Without synchronization, image content and ground truth no longer correspond. Bilinear interpolation on masks can create illegal labels; normalization on masks changes categorical IDs into meaningless values. Without normalization, an ImageNet-pretrained encoder sees an unexpected input distribution. The transform raises an error for a multichannel mask instead of silently using wrong labels.

## Test and troubleshooting

Use the synthetic check in `scripts/verify_phase2.py`: it encodes a known class pattern in image red values and mask IDs, disables colour jitter, then asserts transformed coordinates match. Expected result is `Synthetic synchronization check: passed`; this is not a dataset metric. If torchvision imports fail, install the `requirements.txt` packages in Colab. If labels exceed 9, inspect the source mask mode and approved manifest rather than clipping IDs.

## Viva questions

1. Why nearest neighbor for masks? It preserves discrete labels.
2. Why use four rotation angles? They preserve the square 512×512 grid without arbitrary-angle label artifacts.
3. Why normalize images? To match pretrained ResNet101 input statistics.
4. Why no validation augmentation? Evaluation must be deterministic and comparable.
5. Why is the mask `long`? PyTorch cross-entropy expects integer class indices.
