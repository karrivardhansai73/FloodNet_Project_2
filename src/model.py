"""PSPNet with a dilated torchvision ResNet101 encoder for FloodNet classes."""

from typing import Dict, List, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as functional
from torchvision.models import ResNet101_Weights, resnet101


def _group_count(channels: int, maximum_groups: int = 32) -> int:
    """Return a GroupNorm group count that divides ``channels`` exactly."""
    for groups in range(min(channels, maximum_groups), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ResNet101Backbone(nn.Module):
    """Expose ResNet101 stage feature maps while omitting classification layers."""

    def __init__(self, pretrained: bool = True, output_stride: int = 8) -> None:
        """Create a trainable dilated ResNet101 encoder using torchvision weights."""
        super().__init__()
        if output_stride != 8:
            raise ValueError("This PSPNet implementation supports output_stride=8 only.")
        weights = ResNet101_Weights.IMAGENET1K_V1 if pretrained else None
        network = resnet101(weights=weights, replace_stride_with_dilation=[False, True, True])
        # Retain only feature-extraction modules; avgpool and fc are unused.
        self.conv1 = network.conv1
        self.bn1 = network.bn1
        self.relu = network.relu
        self.maxpool = network.maxpool
        self.layer1 = network.layer1
        self.layer2 = network.layer2
        self.layer3 = network.layer3
        self.layer4 = network.layer4

    def forward(self, image: Tensor) -> Dict[str, Tensor]:
        """Return named tensors from each encoder stage for inspection and heads."""
        initial = self.relu(self.bn1(self.conv1(image)))
        pooled = self.maxpool(initial)
        layer1 = self.layer1(pooled)
        layer2 = self.layer2(layer1)
        layer3 = self.layer3(layer2)
        layer4 = self.layer4(layer3)
        return {"initial": initial, "maxpool": pooled, "layer1": layer1,
                "layer2": layer2, "layer3": layer3, "layer4": layer4}


class PyramidPoolingModule(nn.Module):
    """Collect global and multi-scale context from a final encoder feature map."""

    def __init__(self, in_channels: int = 2048, reduction_channels: int = 512,
                 bins: Sequence[int] = (1, 2, 3, 6)) -> None:
        """Build one adaptive-pooling branch for every requested spatial bin."""
        super().__init__()
        if not bins or any(not isinstance(bin_size, int) or bin_size < 1 for bin_size in bins):
            raise ValueError("bins must contain one or more positive integers.")
        self.bins = tuple(bins)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(bin_size),
                nn.Conv2d(in_channels, reduction_channels, kernel_size=1, bias=False),
                nn.GroupNorm(_group_count(reduction_channels), reduction_channels),
                nn.ReLU(inplace=True),
            )
            for bin_size in self.bins
        ])

    def forward(self, features: Tensor) -> Tensor:
        """Return original features concatenated with upsampled pooled branches."""
        output, _ = self.forward_with_branches(features)
        return output

    def forward_with_branches(self, features: Tensor) -> Tuple[Tensor, List[Tensor]]:
        """Return PPM output plus upsampled branch tensors for explicit verification."""
        output, _, upsampled_branches = self.forward_with_details(features)
        return output, upsampled_branches

    def forward_with_details(self, features: Tensor) -> Tuple[Tensor, List[Tensor], List[Tensor]]:
        """Return concatenation, raw pooled tensors, and reduced upsampled tensors."""
        target_size = features.shape[-2:]
        raw_pooled = [branch[0](features) for branch in self.branches]
        reduced_branches = [branch[1:](pooled) for branch, pooled in zip(self.branches, raw_pooled)]
        upsampled_branches = [functional.interpolate(branch, size=target_size, mode="bilinear", align_corners=False)
                              for branch in reduced_branches]
        return torch.cat([features, *upsampled_branches], dim=1), raw_pooled, upsampled_branches


class SegmentationHead(nn.Module):
    """Convert a feature map into full-resolution, raw per-class logits."""

    def __init__(self, in_channels: int, hidden_channels: int, num_classes: int,
                 dropout: float = 0.1) -> None:
        """Create convolution, GroupNorm, ReLU, dropout, and class projection layers."""
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the interval [0, 1).")
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(hidden_channels), hidden_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(hidden_channels, num_classes, kernel_size=1),
        )

    def forward(self, features: Tensor, output_size: Tuple[int, int]) -> Tensor:
        """Project features to classes and bilinearly upsample logits to input size."""
        logits = self.block(features)
        return functional.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


class PSPNet(nn.Module):
    """PSPNet semantic segmentation model with main and optional auxiliary heads."""

    def __init__(self, num_classes: int = 10, backbone: str = "resnet101", pretrained: bool = True,
                 output_stride: int = 8, pyramid_bins: Sequence[int] = (1, 2, 3, 6),
                 dropout: float = 0.1, auxiliary_head: bool = True) -> None:
        """Assemble the ResNet101 encoder, PPM, main head, and auxiliary head."""
        super().__init__()
        if backbone.lower() != "resnet101":
            raise ValueError("PSPNet currently supports backbone='resnet101' only.")
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")
        self.num_classes = num_classes
        self.auxiliary_head_enabled = auxiliary_head
        self.backbone = ResNet101Backbone(pretrained=pretrained, output_stride=output_stride)
        self.pyramid_pooling = PyramidPoolingModule(2048, 512, pyramid_bins)
        self.main_head = SegmentationHead(4096, 512, num_classes, dropout)
        self.auxiliary_head = SegmentationHead(1024, 256, num_classes, dropout) if auxiliary_head else None
        self._initialize_new_layers()

    def _initialize_new_layers(self) -> None:
        """Initialize only layers added to PSPNet, preserving pretrained backbone weights."""
        for module in (self.pyramid_pooling, self.main_head, self.auxiliary_head):
            if module is None:
                continue
            for layer in module.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def forward(self, image: Tensor) -> Dict[str, Tensor]:
        """Return main logits always and auxiliary logits only during training."""
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(f"Expected image shape [B, 3, H, W], received {tuple(image.shape)}.")
        output_size = image.shape[-2:]
        features = self.backbone(image)
        main_logits = self.main_head(self.pyramid_pooling(features["layer4"]), output_size)
        outputs = {"out": main_logits}
        if self.training and self.auxiliary_head is not None:
            outputs["aux"] = self.auxiliary_head(features["layer3"], output_size)
        return outputs
