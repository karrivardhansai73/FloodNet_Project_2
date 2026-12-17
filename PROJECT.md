# FloodNet Semantic Segmentation Project Requirements

## Goal and scope

Build a pixel-wise, ten-class semantic-segmentation model for FloodNet Challenge Track 1 aerial imagery. The initial approved architecture is PSPNet with an ImageNet-pretrained ResNet101 backbone. Prioritize segmentation accuracy. Drone integration, Jetson Nano deployment, and hardware optimization are out of scope.

Training is designed for Google Colab GPU, with permanent artifacts in Google Drive. Do not run full training on the local CPU.

## Dataset and labels

Dataset location in Colab: `/content/drive/MyDrive/FloodNet-Project/archive (1)/FloodNet Challenge - Track 1`.

Labeled data are under `Train/Labeled/Flooded` and `Train/Labeled/Non-Flooded`, each with `image/` and `mask/`. The 1,047 unlabeled training images must not be used for supervised training in the current work. Official Validation and Test image folders contain no masks; create internal splits from approved labeled pairs instead.

Class IDs: 0 Background; 1 Flooded Building; 2 Non-Flooded Building; 3 Flooded Road; 4 Non-Flooded Road; 5 Water; 6 Tree; 7 Vehicle; 8 Pool; 9 Grass. Masks are single-channel integer-ID PNG files, not grayscale photographs.

Known data quality findings: 398 potential pairs, 339 initially dimension-valid pairs, and 59 dimension-mismatched pairs. Some mismatches may reflect resized annotations but can also be spatially inaccurate. Use only pairs approved in the final dataset manifest. Keep recognizable overlapping aerial scenes in one split to prevent leakage.

## Required data processing

Load approved pairs from `final_dataset.json`. Produce reproducible approximately 80:10:10 train/validation/test splits with seed 42; preserve rare classes where possible and verify every class is in training. Permanently save split manifests. Never modify or delete original data.

Initially resize to 512 x 512: bilinear interpolation for RGB images and nearest-neighbor interpolation for masks. Normalize RGB tensors with ImageNet statistics; never normalize mask class IDs. Use synchronized geometric augmentation only for training, and deterministic preprocessing for validation/testing. Expected shapes are image `[3, 512, 512]` float and mask `[512, 512]` long.

## Model and training proposal

Use PSPNet with a dilated ResNet101 backbone, PPM scales 1, 2, 3, and 6, feature concatenation, main head, and auxiliary head during training. Model input is `[B, 3, 512, 512]`, logits are `[B, 10, 512, 512]`, and prediction is `argmax` along class dimension. Feed raw logits to `CrossEntropyLoss`; do not apply softmax first.

Initial proposed settings: batch size 4 (adjust for GPU memory), 30 epochs, SGD, learning rate 0.0001, momentum 0.9, weight decay 0.0001, polynomial learning-rate decay with power 0.9, weighted cross-entropy, auxiliary-loss weight 0.4, mixed precision when supported, validation mIoU model selection, checkpoints each epoch, and resume support. Handle batch normalization appropriately for small batches. These settings are experimental proposals, not paper-reproduction claims.

## Evaluation requirements

Measure training/validation loss, pixel accuracy, class-wise IoU, foreground mIoU, all-class mIoU, Dice score, and a confusion matrix. Explicitly report the treatment of absent evaluation classes. Generate loss, accuracy, mIoU, class-IoU, and confusion-matrix plots; original/ground-truth/prediction comparisons; and overlays. Save the best model and actual results in Google Drive. Do not tune on the held-out test split or fabricate metrics.
