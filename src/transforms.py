"""Synchronized PIL-to-PyTorch transformations for FloodNet image-mask pairs."""

import random
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torchvision.transforms import functional as functional_transforms
from torchvision.transforms.functional import InterpolationMode


class FloodNetTransforms:
    """Resize and convert an RGB image plus integer-ID segmentation mask.

    Geometric choices are sampled once and applied to both inputs, preserving
    their pixel correspondence. Colour augmentation is deliberately image-only.
    """

    def __init__(self, image_size: Sequence[int] = (512, 512), training: bool = False,
                 horizontal_flip_probability: float = 0.5, vertical_flip_probability: float = 0.5,
                 brightness_jitter: float = 0.1, contrast_jitter: float = 0.1,
                 mean: Sequence[float] = (0.485, 0.456, 0.406),
                 std: Sequence[float] = (0.229, 0.224, 0.225),
                 random_generator: Optional[random.Random] = None) -> None:
        """Store configurable preprocessing and augmentation parameters."""
        if len(image_size) != 2 or min(image_size) <= 0:
            raise ValueError("image_size must contain two positive integers.")
        if any(not 0.0 <= probability <= 1.0 for probability in (horizontal_flip_probability, vertical_flip_probability)):
            raise ValueError("Flip probabilities must be between 0 and 1.")
        if brightness_jitter < 0 or contrast_jitter < 0:
            raise ValueError("Brightness and contrast jitter values cannot be negative.")
        self.image_size = tuple(int(value) for value in image_size)
        self.training, self.horizontal_flip_probability = training, horizontal_flip_probability
        self.vertical_flip_probability = vertical_flip_probability
        self.brightness_jitter, self.contrast_jitter = brightness_jitter, contrast_jitter
        self.mean, self.std = tuple(mean), tuple(std)
        self.random_generator = random_generator or random

    def __call__(self, image: Image.Image, mask: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return normalized ``[3, H, W]`` float image and ``[H, W]`` long mask."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        image = functional_transforms.resize(image, self.image_size, interpolation=InterpolationMode.BILINEAR)
        mask = functional_transforms.resize(mask, self.image_size, interpolation=InterpolationMode.NEAREST)
        if self.training:
            image, mask = self._apply_geometric_augmentations(image, mask)
            image = self._apply_colour_augmentations(image)
        image_tensor = functional_transforms.normalize(functional_transforms.to_tensor(image), mean=self.mean, std=self.std)
        mask_array = np.asarray(mask)
        if mask_array.ndim != 2:
            raise ValueError("A segmentation mask must be a single-channel image of class IDs.")
        return image_tensor, torch.from_numpy(np.array(mask_array, copy=True)).long()

    def _apply_geometric_augmentations(self, image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
        """Apply the same flips and 90-degree rotation to both spatial inputs."""
        if self.random_generator.random() < self.horizontal_flip_probability:
            image, mask = functional_transforms.hflip(image), functional_transforms.hflip(mask)
        if self.random_generator.random() < self.vertical_flip_probability:
            image, mask = functional_transforms.vflip(image), functional_transforms.vflip(mask)
        rotations = self.random_generator.choice((0, 90, 180, 270))
        if rotations:
            image = functional_transforms.rotate(image, rotations, interpolation=InterpolationMode.BILINEAR)
            mask = functional_transforms.rotate(mask, rotations, interpolation=InterpolationMode.NEAREST)
        return image, mask

    def _apply_colour_augmentations(self, image: Image.Image) -> Image.Image:
        """Apply mild RGB-only brightness and contrast changes during training."""
        if self.brightness_jitter:
            image = ImageEnhance.Brightness(image).enhance(self.random_generator.uniform(1 - self.brightness_jitter, 1 + self.brightness_jitter))
        if self.contrast_jitter:
            image = ImageEnhance.Contrast(image).enhance(self.random_generator.uniform(1 - self.contrast_jitter, 1 + self.contrast_jitter))
        return image


def build_transforms(training: bool, image_size: Sequence[int] = (512, 512), **kwargs: object) -> FloodNetTransforms:
    """Build training or deterministic validation/test transformations."""
    return FloodNetTransforms(image_size=image_size, training=training, **kwargs)
