import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import main


class WebcamLoopTests(unittest.TestCase):
    def test_detections_keep_normalized_coordinates_and_skip_bad_hands(self):
        def hand(x, y, size=21):
            return SimpleNamespace(landmark=[SimpleNamespace(x=x, y=y) for _ in range(size)])

        valid = hand(1.2, -0.1)
        detections = main.hand_detections([hand(float("nan"), 0.5), hand(0.5, 0.5, 9), valid])
        self.assertEqual(detections, [(1.0, 0.0, valid.landmark)])

    def test_camera_and_landmarker_close_when_inference_fails(self):
        with (
            patch.object(main.cv2, "VideoCapture") as open_camera,
            patch.object(main.cv2, "destroyAllWindows") as close_windows,
            patch.object(main.mp_hands, "Hands") as open_hands,
            patch.object(main, "run_inference", side_effect=RuntimeError("bad frame")),
            patch.object(main.sys, "argv", ["main.py"]),
        ):
            with self.assertRaisesRegex(RuntimeError, "bad frame"):
                main.main()
            open_camera.return_value.release.assert_called_once()
            open_hands.return_value.__exit__.assert_called_once()
            close_windows.assert_called_once()

    def test_inference_recreates_glow_buffers_for_a_new_frame_size(self):
        frames = [np.zeros((24, 32, 3), dtype=np.uint8), np.zeros((32, 40, 3), dtype=np.uint8)]
        cap = SimpleNamespace(read=iter([(True, frame) for frame in frames] + [(False, None)]).__next__)
        hands = SimpleNamespace(process=lambda frame: SimpleNamespace(multi_hand_landmarks=[]))

        with (
            patch.object(main.S.SealRecognizer, "load", return_value=None),
            patch.object(main.cv2, "imshow"),
            patch.object(main.cv2, "waitKey", return_value=-1),
            patch.object(main.FX, "GlowLayers", wraps=main.FX.GlowLayers) as create_layers,
        ):
            main.run_inference(cap, hands)

        self.assertEqual([call.args[0] for call in create_layers.call_args_list],
                         [frame.shape for frame in frames])
