import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import seals


class SealTemplateTests(unittest.TestCase):
    def test_load_recovers_valid_samples_from_a_mixed_recording(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "seals.json"
            path.write_text(json.dumps({
                "version": seals.TEMPLATE_VERSION,
                "seals": {"serpent": [
                    {"hands": 1, "v": [0.25] * 42},
                    {"hands": 2, "v": [1.0]},
                    {"hands": 1, "v": ["broken"] * 42},
                ]},
            }))
            with patch.object(seals, "DEFAULT_TEMPLATE_PATH", path):
                recognizer = seals.SealRecognizer.load(path)
                self.assertEqual(recognizer.counts()["serpent"], 1)
                path.write_text("{")
                self.assertIsNone(seals.SealRecognizer.load(path))

    def test_failed_save_preserves_the_previous_recording(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "seals.json"
            with patch.object(seals, "DEFAULT_TEMPLATE_PATH", path):
                recognizer = seals.SealRecognizer()
                recognizer.add_sample("serpent", np.zeros(42), 1)
                recognizer.save(path)
                original = path.read_bytes()
                recognizer.add_sample("serpent", np.full(42, np.nan), 1)
                with self.assertRaises(ValueError):
                    recognizer.save(path)
                self.assertEqual(path.read_bytes(), original)
                self.assertEqual(list(path.parent.iterdir()), [path])

    def test_live_invalid_descriptor_cannot_match(self):
        recognizer = seals.SealRecognizer()
        recognizer.add_sample("serpent", np.zeros(42), 1)
        self.assertEqual(recognizer.accepted(np.full(42, np.nan), 1), (None, None))
        self.assertEqual(recognizer.accepted(np.zeros(42), 1), ("serpent", 0))
