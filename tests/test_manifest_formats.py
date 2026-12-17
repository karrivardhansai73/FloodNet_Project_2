"""Synthetic tests for both supported approved-manifest schemas.

These tests create temporary JSON only. They do not read, alter, or require the
real FloodNet manifest or dataset.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.split_dataset import load_and_validate_manifest


class ManifestFormatTests(unittest.TestCase):
    """Confirm legacy and canonical records normalize to the same key format."""

    def _load_temporary_manifest(self, records):
        """Write supplied synthetic records into a temporary JSON file and load it."""
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / "final_dataset.json"
            manifest_path.write_text(json.dumps(records), encoding="utf-8")
            return load_and_validate_manifest(manifest_path)

    def test_legacy_image_mask_keys_normalize(self):
        """Legacy absolute Colab paths become canonical image_path/mask_path keys."""
        samples = self._load_temporary_manifest([{
            "image": "/content/drive/MyDrive/FloodNet-Project/data/6704.jpg",
            "mask": "/content/drive/MyDrive/FloodNet-Project/data/6704_lab.png",
            "category": "Flooded",
        }])
        self.assertEqual(samples[0]["image_id"], "6704")
        self.assertEqual(samples[0]["image_path"], "/content/drive/MyDrive/FloodNet-Project/data/6704.jpg")
        self.assertNotIn("image", samples[0])
        self.assertNotIn("mask", samples[0])

    def test_canonical_keys_and_scene_group_are_preserved(self):
        """Canonical relative paths and an explicit scene group remain unchanged."""
        samples = self._load_temporary_manifest({"samples": [{
            "image_id": "example_01", "image_path": "Train/image/example_01.jpg",
            "mask_path": "Train/mask/example_01.png", "category": "Non-Flooded",
            "scene_group_id": "verified_scene_a",
        }]})
        self.assertEqual(samples[0]["image_id"], "example_01")
        self.assertEqual(samples[0]["scene_group_id"], "verified_scene_a")
        self.assertEqual(samples[0]["image_path"], "Train/image/example_01.jpg")


if __name__ == "__main__":
    unittest.main(verbosity=2)
