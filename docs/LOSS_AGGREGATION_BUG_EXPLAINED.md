# Baseline loss-aggregation bug and correction

## What happened

The completed baseline’s weights, validation metrics, and best checkpoint are preserved. However, its archived training/validation loss curves are unreliable. The cause was Python chained assignment in `train.py`, not PSPNet, weighted cross-entropy, the optimizer, or the dataset.

Old training code used `main_numerator = total_numerator = torch.zeros(...)`. This creates one tensor object and gives it two names; it does not create two tensors. Tensor `+=` is an in-place operation: it changes that existing object. Therefore adding the main-loss numerator and then total-loss numerator changed the same accumulator. Both reported fields became the same combined quantity.

Old validation code used `numerator = denominator_total = torch.zeros(...)`. For a batch with loss `L` and loss denominator `D`, it performed `shared += L*D` and then `shared += D`. At epoch end it returned `shared/shared`, exactly 1.0. This explains the repeated final validation loss of 1.0.

## Corrected aggregation

`train_one_epoch` now creates three independent scalar tensors: `main_numerator`, `auxiliary_numerator`, and `total_numerator`, plus independent `denominator_total`. For each batch it adds `loss × denominator` to the matching numerator. Weighted PyTorch cross entropy with `reduction="mean"` divides by the sum of target-class weights, so `_loss_denominator` supplies that same denominator. At epoch end:

```text
main_epoch = sum(main_batch_loss × batch_denominator) / sum(batch_denominator)
aux_epoch = sum(aux_batch_loss × batch_denominator) / sum(batch_denominator)
total_epoch = sum(total_batch_loss × batch_denominator) / sum(batch_denominator)
```

With a constant auxiliary weight 0.4, floating-point values should satisfy `total_epoch ≈ main_epoch + 0.4 × aux_epoch`. Validation now also uses two independent tensors and reports only main loss because PSPNet evaluation intentionally returns no auxiliary output.

## Why model updates were unaffected

Before any reporting accumulator was changed, the training loop calculated `unscaled_total = losses["total"]`, called `scaler.scale(loss_for_backward).backward()`, then `scaler.step(optimizer)`. `losses.py` computes `main + 0.4 × aux` whenever PSPNet emits `aux`. `model.train()` is called at the start of every epoch. BatchNorm freezing sets only individual BatchNorm modules to evaluation behavior; it does not set the PSPNet parent to evaluation mode, so the auxiliary head remains active. Consequently, the bug changed recorded losses, not the gradient objective used to update parameters.

## Test prevention

The original training test checked only that a loss was finite and that a parameter changed. It could not detect two equal but wrong logged fields. New tests compare independent manual weighted references across batches with unequal denominators, verify main/aux/total separately, confirm validation parameters do not change, confirm auxiliary-head gradients are finite and nonzero, and confirm BatchNorm freeze preserves `model.training`. The selection-metric test also verifies that the configured checkpoint rule is actually consumed.

## Historical handling

Never overwrite the archived baseline history, plots, checkpoint, or run configuration. Do not infer historical corrected training losses from the saved checkpoint; batch-by-batch losses were not retained. `verify_baseline.py` uses the corrected validation function to create a new, clearly separate `baseline_reverification` result directory. Any history restored from an old checkpoint must be labelled as affected by the original loss-reporting bug.
