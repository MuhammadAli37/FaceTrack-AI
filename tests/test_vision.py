"""Synthetic-image test: verifies model I/O, not human recognition accuracy."""
import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
    from vision import train_model, load_model, png_bytes, make_detector
    HAS_VISION = hasattr(cv2, "face")
except ImportError:
    HAS_VISION = False

from core import Store


@unittest.skipUnless(HAS_VISION, "OpenCV contrib not installed")
class VisionTests(unittest.TestCase):
    def test_model_train_save_and_predict(self):
        detector = make_detector()
        self.assertFalse(detector.empty())
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory))
            rng = np.random.default_rng(42)
            image_a = rng.integers(0, 256, size=(160, 160), dtype=np.uint8)
            image_b = np.tile(np.arange(160, dtype=np.uint8), (160, 1))
            a = store.save_person("Person A", [png_bytes(image_a)] * 10)
            store.save_person("Person B", [png_bytes(image_b)] * 10)
            self.assertEqual(train_model(store), (2, 20))
            recognizer, labels = load_model(store)
            label, distance = recognizer.predict(image_a)
            self.assertEqual(labels[str(label)]["id"], a["id"])
            self.assertAlmostEqual(distance, 0.0, places=5)
