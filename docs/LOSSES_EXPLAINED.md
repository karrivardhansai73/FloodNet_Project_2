# `losses.py` explained

## Purpose and inputs

This module converts only saved training pixel frequencies into optional class weights and computes differentiable weighted cross-entropy for PSPNet. It does not read validation/test statistics, change manifests, or optimize a model. `model.py` returns raw logits under `out` and sometimes `aux`; a future `train.py` will call `SegmentationCrossEntropyLoss`, call `.backward()` on `result["total"]`, and log the other returned values.

## Imports and objects

`json` reads the splitter output; `math` checks finite numbers and frequency sum; `warnings` clearly reports an explicitly allowed missing class; `dataclass` makes an immutable named statistics container; `Path` handles file locations; typing documents accepted inputs; `torch` creates tensors; and `nn` supplies `Module` and `CrossEntropyLoss`. `TrainingClassStatistics` has `frequencies` (float32, class-ID order 0–9) and `missing_classes` (a Python list).

`load_training_class_statistics(path, num_classes=10)` expects the exact top-level schema written by `split_dataset.py`: `{ "pixel_counts": ..., "pixel_frequencies": {"0": ..., ..., "9": ...} }`. It loops integer IDs 0 through 9, not arbitrary JSON dictionary order. It rejects missing, negative, NaN, infinite, or non-normalized frequencies. A valid frequency vector sums to 1 because frequency means `class_pixels / all_training_pixels`.

## Class imbalance and weights

FloodNet contains frequent grass and rare vehicles/pools/flood-related classes. Unweighted cross-entropy counts every pixel equally, so abundant classes can dominate its average. `calculate_class_weights(statistics, strategy="inverse_sqrt_frequency", epsilon=1e-8, allow_missing=False)` supports:

- `none`: every weight is 1.
- `inverse_frequency`: `w_c = 1 / (f_c + epsilon)`.
- `inverse_sqrt_frequency`: `w_c = 1 / sqrt(f_c + epsilon)`.

For frequency 0.01, inverse frequency is about 100 while inverse-square-root is 10. Direct inverse weighting can make a tiny or noisy class dominate gradients, so inverse square root is the proposed baseline. After calculation, positive weights are divided by their own mean. If weights are `[2, 4, 6]`, mean is 4 and normalized weights are `[0.5, 1, 1.5]`; this preserves relative emphasis while keeping average loss scale stable. `epsilon` avoids numeric division by zero but is not used to pretend an absent class exists.

A zero-frequency class is listed in `missing_classes`. Frequency strategies raise by default, because a giant artificial weight would be misleading: no target pixel exists to learn it. Passing `allow_missing=True` explicitly assigns it weight zero and emits a warning. The returned weights are finite float32 CPU tensors and move to CUDA when the loss module moves. `none` remains ones because it does not rely on frequencies.

## Cross-entropy mathematics

For a pixel with logits `[2, 1, 0]`, softmax probabilities are approximately `[0.665, 0.245, 0.090]`. If ground truth is class 0, negative log-likelihood is `-log(0.665) ≈ 0.408`. Cross entropy averages these values across valid pixels; weighted cross entropy multiplies that pixel’s contribution by its ground-truth class weight. PyTorch `CrossEntropyLoss` combines softmax and negative log-likelihood stably, so `model.py` must provide raw `[B, C, H, W]` logits. Applying softmax first changes the required input and can reduce numerical stability. Applying `argmax` discards scores and is non-differentiable, so it must never precede training loss.

`SegmentationCrossEntropyLoss(class_weights=None, num_classes=10, auxiliary_loss_weight=0.4, ignore_index=255)` is an `nn.Module`. `super().__init__()` registers module state. Its contained `nn.CrossEntropyLoss` registers supplied class weights as a buffer: buffers are saved/moved with `.to(device)` but are not learned parameters. AMP is compatible because the criterion receives model logits normally; class weights are float32.

`forward(outputs, targets)` requires `outputs["out"]` `[B,10,H,W]` and `targets` long `[B,H,W]`. It checks finite logits, shape agreement, labels 0–9 except `ignore_index`, and at least one nonignored pixel. Background 0 is a real valid class. Fully ignored targets raise rather than producing an invalid mean. Main loss is always calculated. If `aux` is present, total is `main + 0.4 × aux`; otherwise total equals main. Returned tensors remain attached to the computation graph—only future logging should detach them—so `result["total"].backward()` propagates gradients to logits and PSPNet.

## Errors, test, and future experiment

Wrong logits shape, float masks, IDs outside 0–9, NaN logits, missing `out`, and fully ignored masks all raise clear `ValueError`s. `tests/test_losses.py` uses temporary synthetic JSON to prove ordering and weight math, then checks main-only/auxiliary losses and finite gradients. Its values are tests, not FloodNet results. A later controlled experiment could add Dice loss to total loss, but it is intentionally excluded from this baseline so cross-entropy behavior is measured first.

## Viva questions and answers

1. **Why calculate weights only from training pixels?** Validation/test frequencies would leak evaluation information.
2. **What is class imbalance?** Some labels have many more pixels than others.
3. **Why inverse square root?** It helps rare classes less aggressively than direct inverse frequency.
4. **What does epsilon do?** It protects arithmetic near zero, not missing-label semantics.
5. **Why normalize weights?** It keeps their average scale near one.
6. **Why float32 weights?** PyTorch loss expects floating weights compatible with normal model computation.
7. **Why register weights as a buffer?** They move devices and save with the module but are not optimized.
8. **What are logits?** Unnormalized scores for every class.
9. **Why not softmax before CrossEntropyLoss?** The loss computes softmax internally and stably.
10. **Why not argmax before loss?** It removes score information and gradients.
11. **What is negative log-likelihood?** The penalty `-log(probability of correct class)`.
12. **Why auxiliary loss?** It improves gradient flow to earlier features.
13. **Why weight auxiliary loss by 0.4?** It supports, rather than overwhelms, the main output.
14. **What does ignore index 255 mean?** Those target pixels are excluded from loss.
15. **Is background ignored?** No; background is valid class ID 0.
16. **Why reject all-ignored masks?** A mean loss over no valid pixels is undefined.
17. **What makes loss differentiable?** It keeps tensor operations connected to logits.
18. **How does AMP fit?** Autocast changes supported compute precision while loss/backprop remain PyTorch-managed.
