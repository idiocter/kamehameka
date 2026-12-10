import unittest
from types import SimpleNamespace

import main


class WebcamLoopTests(unittest.TestCase):
    def test_detections_keep_normalized_coordinates_and_skip_bad_hands(self):
        def hand(x, y, size=21):
            return SimpleNamespace(landmark=[SimpleNamespace(x=x, y=y) for _ in range(size)])

        valid = hand(1.2, -0.1)
        detections = main.hand_detections([hand(float("nan"), 0.5), hand(0.5, 0.5, 9), valid])
        self.assertEqual(detections, [(1.0, 0.0, valid.landmark)])
