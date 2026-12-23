# `model.py` explained: PSPNet with ResNet101

## Purpose and boundaries

This module defines the Phase 3 model only. It accepts a normalized RGB tensor and returns raw segmentation logits; it does not load data, calculate production losses, optimize weights, train, or write checkpoints. `dataset.py` will provide `[B, 3, H, W]` float tensors, a later `losses.py` will consume logits and integer masks, and a later `train.py` will choose optimizer and epochs.

## Imports and Python concepts

`typing` documents dictionary, list, sequence, and `(height, width)` types. `torch` creates tensors; `Tensor` is its tensor type hint; `nn` supplies reusable neural-network layers; `functional` supplies stateless bilinear interpolation; and `torchvision.models` supplies the reviewed ResNet101 implementation and modern `ResNet101_Weights` enum. No dataset file is imported.

Every model class inherits `nn.Module`. Inheritance means the child receives PyTorch features such as parameter registration, `.train()`, `.eval()`, `.to(device)`, and gradient tracking. `super().__init__()` initializes that parent state. `self` means “this particular object”; assigning `self.layer = ...` registers the layer. `forward()` describes computations when code calls `model(image)`. `nn.Sequential` executes layers in order; `nn.ModuleList` registers a variable-length collection of PPM branches.

## Configuration and public interface

`PSPNet(num_classes=10, backbone="resnet101", pretrained=True, output_stride=8, pyramid_bins=(1,2,3,6), dropout=0.1, auxiliary_head=True)` checks the supported architecture instead of silently substituting another one. The configuration file uses the same values. `num_classes=10` creates one logit channel per FloodNet class. `pretrained=False` is for internet-free tests. `auxiliary_head=True` creates an extra training-only head.

For input `[B, 3, 512, 512]`, `forward` returns `{"out": [B, 10, 512, 512], "aux": [B, 10, 512, 512]}` in training mode. In evaluation mode it returns only `{"out": ...}`. The tensors are raw float logits, not probabilities. A later cross-entropy loss expects raw logits; it applies its own numerically stable softmax. `argmax(logits, dim=1)` produces an integer `[B, 512, 512]` predicted-mask class ID.

## ResNet101 backbone

`ResNet101Backbone` calls `resnet101(weights=ResNet101_Weights.IMAGENET1K_V1 if pretrained else None, replace_stride_with_dilation=[False, True, True])`. The weights enum is the modern torchvision API. Classification-specific `avgpool` and `fc` are deliberately not assigned to the wrapper, so they are not part of the segmentation feature extractor. Backbone parameters default to `requires_grad=True`; `_initialize_new_layers` never visits this backbone, avoiding accidental overwrite of ImageNet weights.

The first 7×7 convolution has 3 input and 64 output channels, stride 2, so `[B,3,512,512]` becomes `[B,64,256,256]`. Max pooling produces `[B,64,128,128]`. ResNet bottleneck stages produce layer1 `[B,256,128,128]`, layer2 `[B,512,64,64]`, layer3 `[B,1024,64,64]`, and layer4 `[B,2048,64,64]`. The script asserts these rather than trusting this document.

A convolution slides a kernel over a feature map. For one 3×3 kernel and a 3×3 input, one output is the nine elementwise products plus bias, summed; for example all-one input and all-one kernel yields 9 before activation. `kernel_size` is the window, `stride` is movement between windows, `padding` supplies border values, and dilation spaces kernel samples apart. A 3×3 kernel with dilation 2 covers a 5×5 receptive-field area while retaining nine weights. Replacing later strides with dilation keeps layer3/layer4 at 64×64 (output stride 8) while increasing context. Without dilation, a standard ResNet reaches output stride 32 and small roads/buildings become much coarser.

Residual bottleneck blocks learn a residual `F(x)` and add the shortcut `x`, so output is `F(x)+x`. This improves gradient flow through deep networks. ResNet101 is named for its 101 learnable-layer convention: initial convolution, 33 bottleneck blocks each with three convolutions, and the original final fully connected layer. PSPNet reuses its convolutional stages but not its classifier.

## Pyramid Pooling Module

`PyramidPoolingModule(in_channels=2048, reduction_channels=512, bins=(1,2,3,6))` creates four branches. Each branch uses `AdaptiveAvgPool2d(bin)`, a 1×1 convolution reducing 2048 to 512, GroupNorm, and ReLU. Adaptive pooling chooses kernel/stride automatically to produce exact spatial grids: a 4×4 matrix pooled to 2×2 averages each approximate 2×2 region; values `[[1,3],[5,7]]` average to 4. The bins 1, 2, 3, and 6 represent global, very coarse, medium, and finer context.

For layer4 `[B,2048,64,64]`, raw pooled tensors are `[B,2048,1,1]`, `[B,2048,2,2]`, `[B,2048,3,3]`, and `[B,2048,6,6]`; after reduction and bilinear upsampling each is `[B,512,64,64]`. `torch.cat(..., dim=1)` joins channel features, not pixels: `2048 + 4×512 = 4096`, yielding `[B,4096,64,64]`.

`forward_with_branches` is a verification-friendly form that returns the concatenation and the four upsampled branch tensors. `forward_with_details` additionally returns the raw adaptive-pooling tensors. Normal model inference calls `forward`, which calls the PPM normally and returns only the concatenated feature map, so the inspection data adds no change to the public PSPNet output interface.

A 1×1 convolution mixes channel information at each location efficiently; it does not examine neighboring pixels. Conventional PSPNet variants often use BatchNorm. BatchNorm needs reliable batch/spatial statistics and can fail for a `[1,512,1,1]` pooled branch during training. GroupNorm divides the 512 channels into divisible groups and normalizes inside each sample, so batch size one is safe. This practical choice means the implementation is PSPNet-inspired, not a claim of exact paper reproduction.

## Main and auxiliary heads

`SegmentationHead` uses a padded 3×3 convolution, GroupNorm, in-place ReLU, `Dropout2d`, and a 1×1 class projection. The main head reduces `[B,4096,64,64]` to 512 channels then emits 10 logits. The auxiliary head reduces layer3 `[B,1024,64,64]` to 256 then emits 10 logits. `Dropout2d(0.1)` randomly zeroes whole feature channels only in training, helping regularization; evaluation disables it.

`functional.interpolate(..., mode="bilinear", align_corners=False)` resizes each class-logit map back to the original image size. Bilinear interpolation is a weighted blend of nearby values. `align_corners=False` gives stable scale behavior and is used consistently in every model upsample. The auxiliary head improves gradients reaching earlier encoder layers; a future training loss may combine main loss plus `0.4 × auxiliary loss`. It is omitted from evaluation to simplify inference.

## Propagation, modes, and resources

Forward propagation maps image numbers to logits. In backward propagation, `loss.backward()` applies the chain rule and stores derivatives in `.grad`; the verification script confirms gradients exist in the backbone, PPM, main head, and auxiliary head. `.train()` enables dropout and returns auxiliary logits. `.eval()` disables dropout and uses evaluation behavior. `torch.no_grad()` prevents gradient storage for inference, reducing memory. Total parameters are all stored values; trainable parameters have `requires_grad=True`. CUDA peak memory is reported only if CUDA exists.

## Verification and expected results

`tests/test_model.py` uses `pretrained=False` and synthetic tensors. `scripts/verify_phase3.py` checks a 128×128 forward/backward smoke test, batch-size-one support, finite logits, gradients, evaluation output, argmax range, and a 512×512 batch-one feature/PPM/output check. Expected architecture shapes are listed above; any printed loss is synthetic and is not a FloodNet accuracy or result. `--pretrained` separately requests ImageNet loading, which may need internet/cache access.

## Troubleshooting

- **Weight download error:** use `pretrained=False`, or enable Colab internet/cache for the separate pretrained check.
- **CUDA out of memory:** keep verification batch size one; do not infer that batch size four fits training.
- **GroupNorm error:** ensure hidden channels remain divisible by the automatic group count.
- **Unexpected 16×16 final feature map for 512 input:** confirm `replace_stride_with_dilation=[False, True, True]` and output stride 8.
- **`aux` missing:** this is correct after `model.eval()` or if `auxiliary_head=False`.
- **Cross-entropy error later:** pass raw `[B,10,H,W]` logits and long `[B,H,W]` labels; do not softmax first.

## Viva questions and answers

1. **Why semantic segmentation instead of classification?** It assigns a class to every pixel, not one class per image.
2. **Why ResNet101?** Its deep residual features are strong and available with ImageNet transfer learning.
3. **What is transfer learning?** Starting from learned ImageNet visual features rather than random weights.
4. **Why remove `fc`?** It produces one image label, while segmentation needs spatial maps.
5. **What is output stride 8?** One final feature pixel corresponds to every 8 input pixels per dimension.
6. **Why dilation?** It enlarges context without another spatial downsample.
7. **Why four PPM bins?** They encode context from global to local scales.
8. **Why 1×1 reductions?** They lower channel cost before upsampling.
9. **Why GroupNorm in PPM?** Batch size one and 1×1 pooling are safe.
10. **What does concatenation do?** It stacks contextual features along channels.
11. **Why is the PPM output 4096 channels?** Original 2048 plus four branches of 512.
12. **Why a 3×3 head convolution?** It combines neighboring contextual features.
13. **What does ReLU do?** It adds nonlinearity by replacing negative values with zero.
14. **What does Dropout2d do?** It randomly removes feature channels during training.
15. **Why auxiliary supervision?** It sends useful gradients to an earlier encoder stage.
16. **Why exclude auxiliary output at inference?** Predictions need only the main head.
17. **What are logits?** Unnormalized per-class scores.
18. **Softmax versus argmax?** Softmax gives probabilities; argmax selects the largest-score class.
19. **Why no softmax before cross entropy?** PyTorch cross entropy performs it stably itself.
20. **Why `no_grad()` in evaluation?** It saves memory and computation for gradients not needed.
21. **What proves the model is trained?** Only measured evaluation after training, not synthetic shape checks.
22. **Why inspect gradients?** It catches disconnected model sections before training.
