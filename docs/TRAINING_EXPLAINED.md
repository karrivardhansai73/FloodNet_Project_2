# `train.py` explained

## Role and flow

This module joins the verified dataset, PSPNet, weighted loss, and metrics modules into explicit training. It does not run merely by import; `python -m src.train` is required. It loads only `train.json`, `val.json`, and training statistics—never `test.json`. Each epoch runs `train_one_epoch`, `validate`, writes history/plots/previews, saves `last_checkpoint.pth`, and updates `best_model.pth` only when validation foreground mIoU improves.

## Configuration and reproducibility

`main` reads `configs/config.yaml`, then accepts explicit `--batch-size`, `--epochs`, `--run-dir`, `--workers`, `--amp`, `--resume`, and `--cache-root` overrides. The saved `run_config.yaml` records the resulting values. Default batch size is 2, epoch budget 30, SGD learning rate 0.0001, momentum 0.9, weight decay 0.0001, accumulation 1, and CUDA AMP enabled. Backbone/head learning rates are both null by default, so `build_optimizer` uses the agreed common rate. Setting both creates separate parameter groups; setting only one is rejected.

An epoch is one pass through 318 training samples. A batch is a small tensor group, initially two images `[2,3,512,512]`. An optimizer step changes weights. With accumulation 2, two microbatch gradients are added before one optimizer step; the loss is divided by 2 before backward propagation. The final incomplete group is also stepped. This reduces memory at the cost of fewer scheduler updates per epoch.

## Optimizer and scheduler

SGD updates a parameter approximately as `v = momentum*v + gradient + weight_decay*weight`, then `weight = weight - learning_rate*v`. Momentum smooths noisy updates; weight decay discourages overly large weights. `PolynomialLRScheduler` starts at the configured rate and, after every successful optimizer update, uses `lr = initial_lr * max(0, 1 - step/total_steps)^0.9`. At step 0 factor is 1; halfway it is positive; at total steps it is 0. It advances after `optimizer.step`, not each microbatch. Its state stores total steps, current step, power, and initial group rates. Resume rejects a changed total-step budget, preventing a silent altered decay plan.

## AMP and gradients

`_autocast` enables CUDA FP16-friendly operations only on CUDA. `GradScaler` multiplies the loss before backward so small FP16 gradients do not underflow, then unscales before checking gradients. FP32 is the normal 32-bit representation; FP16 uses half the memory but has narrower numerical range. If gradients are finite, `scaler.step(optimizer)` and scheduler step occur. Nonfinite loss raises immediately; nonfinite gradients skip the update and therefore do not advance the scheduler. CPU synthetic tests use AMP disabled.

`optimizer.zero_grad(set_to_none=True)` clears old gradients. `loss.backward()` applies the chain rule from scalar loss through PSPNet. `optimizer.step()` changes trainable backbone and head parameters. `model.train()` enables Dropout and auxiliary logits. Optional `freeze_backbone_batch_norm` sets BatchNorm modules to evaluation behavior after `train()`, freezing running mean/variance while leaving affine gamma/beta trainable; this is a practical small-batch policy.

## Loss, metrics, validation, and reporting

`train_one_epoch` calls PSPNet, calculates main and auxiliary loss, and reports both main and total loss. Loss numerators are multiplied by CrossEntropyLoss’s actual denominator (valid pixels or sum of their class weights) before epoch division, so different batch sizes do not receive equal weight. Metrics use detached main logits and one full confusion matrix. Progress shows current loss and LR; returned timing supports later ETA reporting.

`validate` has `@torch.inference_mode()`, calls `model.eval()`, uses only `out`, makes no optimizer update, and aggregates validation loss and one confusion matrix. Undefined class values remain NaN and are recorded. Future selection uses the explicitly configured `training.selection_metric`; the default `validation_foreground_miou` maps to `val_foreground_miou`, not loss or test performance.

`plot_history` writes main/total loss, foreground mIoU, pixel accuracy, and flood-critical mIoU curves from actual history only. `plot_validation_class_iou` writes bars. `save_validation_previews` processes fixed validation-loader order, reverses ImageNet normalization `image = normalized*std + mean`, and saves image, ground truth, prediction, and overlay. They never use test samples.

## Checkpoints and resume

`build_checkpoint` saves model/optimizer/scheduler/scaler state dictionaries, completed epoch, global optimizer step, best score/epoch, history, resolved configuration, split hashes, and RNG state. A state dictionary is tensors/values needed to reconstruct an object; optimizer state includes momentum buffers, so model-only weights are insufficient for an exact resume. `best_model.pth` and `last_checkpoint.pth` live in Drive `checkpoints/<run-name>/`, while history and figures live in Drive `results/<run-name>/`. `load_checkpoint` checks split hashes, model configuration, class names, and scheduler plan before restoring. It resumes at completed epoch + 1. Fine-tuning is intentionally separate: do not pass `--resume` when intentionally loading only model weights with a new optimizer plan.

## Verification modes and troubleshooting

`verify_phase5.py --mode synthetic` tests loops and scheduler without real images. `smoke` makes one fresh real 512×512 CUDA step; `overfit` uses four fixed training samples with deterministic preprocessing for diagnostic improvement; `pilot` runs two real epochs in a separate directory and is not a 30-epoch baseline resume. GPU out-of-memory means lower batch size or use accumulation—not architecture changes. Missing Drive paths, split-hash mismatch, changed total schedule, nonfinite loss, or failed cache space checks stop with clear errors. No verification result is a trained FloodNet result.

## Viva questions and answers

1. Why zero gradients? PyTorch accumulates gradients by default.
2. What is backward propagation? Chain-rule calculation of loss derivatives.
3. Why SGD momentum? It smooths update direction.
4. What is weight decay? A penalty that discourages large weights.
5. Why step LR per optimizer update? Accumulation means microbatches are not updates.
6. What is polynomial decay? Smooth learning-rate reduction toward zero.
7. Why not negative LR? Scheduler clips progress at total steps.
8. Why use AMP? Faster, lower-memory CUDA computation where safe.
9. What does GradScaler prevent? FP16 gradient underflow.
10. Why check finite gradients? To avoid corrupting weights.
11. What is gradient accumulation? Delayed updates over several microbatches.
12. Why model.train? It enables training behavior such as dropout.
13. Why model.eval? It makes validation deterministic and disables dropout.
14. Why special BatchNorm policy? Batch-two statistics can be unstable.
15. Why validate without gradients? Parameters must not change and memory is saved.
16. Why no test loader? Test data must remain unbiased final evaluation.
17. Why save `last_checkpoint` each epoch? It supports interruption recovery.
18. Why save `best_model` separately? It preserves best validation selection.
19. Why save optimizer state? Momentum must continue correctly.
20. Why save scheduler state? LR timing must continue correctly.
21. Why save split hashes? To prevent incompatible resume data.
22. Why local cache? Mounted Drive image reads can be slow.
23. Why is cache optional? Colab storage is temporary/limited.
24. Why fixed validation previews? Epoch comparisons need the same examples.
25. Why is an overfit test useful? It diagnoses whether model/data/loss can learn a tiny fixed set.
26. Why are pilot metrics not final? Two epochs are only a runtime diagnostic.
