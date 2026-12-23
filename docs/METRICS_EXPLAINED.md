# `metrics.py` explained

## Purpose and accumulator design

`SegmentationMetrics` evaluates predictions over a complete validation or test split without modifying data. It accumulates one int64 `[10,10]` confusion matrix, then `compute()` derives all reported metrics. This is important: averaging per-batch mIoU weights a tiny batch equally with a large batch and can be wrong. A future evaluation loop will call `update()` for every batch once, then call `compute()`.

## Imports, constructor, and orientation

`torch` provides device tensors and vectorized counting; `Tensor` and typing document parameters. `SegmentationMetrics(num_classes=10, ignore_index=255, device=None)` allocates zeros on CPU or CUDA. Its rows are ground-truth classes and columns are predicted classes. Thus matrix entry `[true, predicted]` is a pixel count. Background class 0 stays in this matrix; it is excluded only from foreground means.

`reset()` calls in-place `.zero_()`, preserving the selected device. `update(predictions_or_logits, targets)` accepts either logits `[B,C,H,W]` or integer masks `[B,H,W]`. `_to_predictions` uses `torch.argmax(..., dim=1)` for logits: it selects the largest class score per pixel. Direct masks make hand-calculated unit tests easy. Targets must be int64. Invalid shapes, NaN logits, off-device inputs, and IDs outside 0–9 raise errors.

## Vectorized confusion counting

Ignored target pixels are filtered first. Flattened target/prediction pairs are encoded as `true_class * number_of_classes + predicted_class`. With 10 classes, true 3 predicted 7 becomes 37. `torch.bincount` counts every encoded integer at once; reshaping 100 counts into 10 rows and 10 columns produces the matrix. This is much faster and clearer than a Python loop over every 512×512 pixel. Counters are int64 so a long dataset does not overflow normal int32 counts.

For a three-class example with pairs `(0,0), (1,2), (1,1)`, encoded values are 0, 5, and 4. The confusion matrix has counts at row 0 column 0, row 1 column 2, and row 1 column 1. This orientation lets row sums give ground-truth pixel counts and column sums give prediction pixel counts.

## Metric formulas

For class `c`, true positive is diagonal `TP = matrix[c,c]`; false positive is column sum minus TP; false negative is row sum minus TP.

- Precision: `TP / (TP + FP)` — how often predicted class c is correct.
- Recall: `TP / (TP + FN)` — how much real class c was found.
- IoU: `TP / (TP + FP + FN)`.
- Dice/F1: `2TP / (2TP + FP + FN)`.
- Pixel accuracy: sum diagonal / all evaluated pixels.

If TP=8, FP=2, FN=4, IoU is `8/(8+2+4)=0.571` and Dice is `16/(16+2+4)=0.727`. Dice is typically higher because it doubles overlap. `_safe_divide` returns `NaN` when its denominator is zero. This is intentional: an absent class in both prediction and ground truth has undefined IoU, not perfect IoU. If ground truth is absent but false positives exist, union is nonzero and IoU is correctly zero. `undefined_iou_classes`, plus precision/recall lists, report exclusions.

`_nanmean` averages only defined values and returns NaN when every requested value is undefined. `mean_iou` and `mean_dice` include class 0; foreground means use IDs 1–9; `flood_critical_mean_iou` uses IDs 1 and 3. `ground_truth_pixel_counts` and `prediction_pixel_counts` show each class’s row and column totals. High pixel accuracy can still accompany poor mIoU when grass/background dominate pixels while rare flooded structures are missed.

## Connections, errors, and tests

`model.py` provides logits, `losses.py` uses targets during learning, and a future evaluator will give the same targets plus model predictions to this accumulator. `scripts/verify_phase4.py` displays a synthetic matrix and derived metrics. `tests/test_metrics.py` manually checks perfect masks, a partial multi-batch matrix, absent classes, false-positive-only classes, ignore index behavior, logits argmax, and reset. These tests do not represent FloodNet performance.

## Viva questions and answers

1. **Why rows are ground truth?** Row sums then directly count real class pixels.
2. **What is TP?** Pixels whose true and predicted class are the same class.
3. **What is FP?** Pixels predicted as a class when ground truth differs.
4. **What is FN?** Real class pixels predicted as something else.
5. **Why use argmax?** A segmentation mask needs one highest-score class per pixel.
6. **Why use bincount?** It vectorizes millions of pixel pairs efficiently.
7. **Why int64 counts?** It safely accumulates large pixel totals.
8. **Why accumulate before mIoU?** It gives every pixel proper weight across batches.
9. **What is IoU?** Intersection divided by union for one class.
10. **What is Dice?** Twice intersection divided by combined predicted/true size.
11. **Precision versus recall?** Precision penalizes false positives; recall penalizes false negatives.
12. **Why can precision be undefined?** No pixel was predicted as that class.
13. **Why can recall be undefined?** No ground-truth pixel exists for that class.
14. **Why is absent-both IoU NaN?** There is no union to evaluate.
15. **Why is false-positive-only IoU zero?** The predicted union exists but intersection is empty.
16. **Why exclude background from foreground mIoU?** To focus one summary on meaningful nonbackground classes.
17. **Why retain background in the matrix?** Its mistakes still matter and enable all-class metrics.
18. **Why report flood-critical IoU?** Classes 1 and 3 directly describe flooded buildings and roads.
