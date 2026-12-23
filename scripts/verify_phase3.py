"""Synthetic verification for PSPNet architecture; this script does not train it."""

import argparse
import sys
from pathlib import Path

import torch
from torch.nn import functional as functional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import PSPNet


def parameter_count(model: torch.nn.Module) -> tuple[int, int]:
    """Return total and trainable parameter counts."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


def verify_backbone_and_ppm(model: PSPNet, device: torch.device) -> None:
    """Assert required 512-square backbone and pyramid-pooling tensor dimensions."""
    expected = {"initial": (1, 64, 256, 256), "maxpool": (1, 64, 128, 128),
                "layer1": (1, 256, 128, 128), "layer2": (1, 512, 64, 64),
                "layer3": (1, 1024, 64, 64), "layer4": (1, 2048, 64, 64)}
    model.eval()
    with torch.no_grad():
        features = model.backbone(torch.randn(1, 3, 512, 512, device=device))
        pooled, raw_pooled, branches = model.pyramid_pooling.forward_with_details(features["layer4"])
        outputs = model(torch.randn(1, 3, 512, 512, device=device))
    for name, shape in expected.items():
        assert tuple(features[name].shape) == shape, f"{name}: expected {shape}, got {tuple(features[name].shape)}"
    assert [tuple(branch.shape) for branch in raw_pooled] == [(1, 2048, 1, 1), (1, 2048, 2, 2),
                                                               (1, 2048, 3, 3), (1, 2048, 6, 6)]
    assert [tuple(branch.shape) for branch in branches] == [(1, 512, 64, 64)] * 4
    assert tuple(pooled.shape) == (1, 4096, 64, 64)
    assert tuple(outputs["out"].shape) == (1, 10, 512, 512)
    assert torch.isfinite(outputs["out"]).all()
    predicted = torch.argmax(outputs["out"], dim=1)
    assert tuple(predicted.shape) == (1, 512, 512)
    assert predicted.min() >= 0 and predicted.max() < 10
    print("512x512 backbone, PPM, logits, and predicted-mask checks: passed")


def verify_backward_pass(model: PSPNet, device: torch.device) -> None:
    """Run a small synthetic loss/backward pass and confirm gradients reach all parts."""
    model.train()
    image = torch.randn(1, 3, 128, 128, device=device)
    target = torch.randint(0, 10, (1, 128, 128), device=device)
    outputs = model(image)
    loss = functional.cross_entropy(outputs["out"], target) + 0.4 * functional.cross_entropy(outputs["aux"], target)
    loss.backward()
    modules = {"backbone": model.backbone, "pyramid pooling": model.pyramid_pooling,
               "main head": model.main_head, "auxiliary head": model.auxiliary_head}
    for name, module in modules.items():
        assert module is not None and any(parameter.grad is not None for parameter in module.parameters()), f"No gradient reached {name}."
    assert torch.isfinite(loss)
    print(f"128x128 synthetic forward/backward check: passed (loss={loss.item():.4f}; not a training result)")


def main() -> None:
    """Construct the model and run CPU/CUDA-safe architectural smoke tests."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained", action="store_true", help="Download/load ImageNet ResNet101 weights for this verification.")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model = PSPNet(pretrained=args.pretrained).to(device)
    total, trainable = parameter_count(model)
    print(f"Parameters: total={total:,}, trainable={trainable:,}")
    verify_backward_pass(model, device)
    model.zero_grad(set_to_none=True)
    verify_backbone_and_ppm(model, device)
    if device.type == "cuda":
        print(f"Peak CUDA memory: {torch.cuda.max_memory_allocated(device) / 1024**2:.1f} MiB")
    print("Evaluation mode returns only {'out': logits}; synthetic checks are not trained-model results.")


if __name__ == "__main__":
    main()
