# FloodNet Semantic Segmentation: Project Overview

This project will build a PyTorch semantic-segmentation system for the FloodNet Challenge Track 1 dataset. The selected initial architecture is PSPNet with an ImageNet-pretrained ResNet101 backbone and ten output classes.

## Current phase

Phase 1 creates a safe, reproducible project scaffold only. No dataset pairs have been selected, no images or masks have been transformed, no model has been implemented, and no training has been run.

## Data policy

The original dataset remains outside this project folder and must never be modified or deleted. Future supervised experiments will use only image-mask pairs approved in `final_dataset.json`. Official validation and test images have no labels, so future internal splits will be created only from approved labeled samples.

## Planned workflow

1. Approve aligned labeled pairs and create a final dataset manifest.
2. Create deterministic, leakage-aware train/validation/test split manifests.
3. Implement preprocessing and synchronized augmentation.
4. Implement and test PSPNet with ResNet101.
5. Train in Google Colab with checkpoints saved to Google Drive.
6. Evaluate held-out test data once, using the metrics and visual reports specified in `PROJECT.md`.

## Important constraints

- Input images and masks will initially be resized to 512 by 512, using bilinear and nearest-neighbor interpolation respectively.
- Masks contain class IDs, not photographic grayscale values; they must remain integer tensors.
- Class weights must be calculated from the training split only.
- Model selection will use validation mIoU; the held-out test split is not for tuning.
- Reported metrics must come from actual runs, never estimates.
