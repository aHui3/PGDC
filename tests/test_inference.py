"""Small deterministic checks for the public inference and evaluation protocol."""
import unittest

import numpy as np
import torch

from pgdc.inference import Predictor, prepare, union_mask
from pgdc.metrics import metrics


class InferenceTest(unittest.TestCase):
    def test_original_coordinates(self):
        pixels, geo = prepare(np.zeros((200, 400, 3), np.uint8))
        self.assertEqual(tuple(pixels.shape), (3, 640, 640))
        boxes = torch.tensor([[20., 40., 180., 140.]])
        torch.testing.assert_close(geo.restore(geo.prompts(boxes.numpy())), boxes)

    def test_top_three_exemplars(self):
        boxes = torch.tensor([[0, 0, 8, 8], [8, 0, 16, 8], [0, 8, 8, 16], [8, 8, 16, 16]])
        mask = union_mask(boxes, (16, 16))
        torch.testing.assert_close(mask, torch.tensor([[[1., 1.], [1., 0.]]]))

    def test_mixed_batch(self):
        # Only the first image has a usable exemplar. The other must skip pass 2.
        def detector(images, text, masks=None):
            if masks is None:
                return torch.tensor([[[16.], [16.], [16.], [16.], [.02]],
                                     [[16.], [16.], [16.], [16.], [.0001]]])
            self.assertEqual(len(images), 1)
            self.assertEqual(masks.sum().item(), 4)
            return torch.tensor([[[16.], [16.], [16.], [16.], [.8]]])

        predictor = Predictor.__new__(Predictor)
        predictor.device = "cpu"
        predictor.model = detector
        predictor.queries = lambda phrases: torch.zeros(len(phrases), 1, 512)
        result = predictor.predict(torch.zeros(2, 3, 32, 32), ["car", "bus"], ["text", "twopass"])
        self.assertEqual(result["fallback"], [False, True])
        self.assertEqual(list(map(len, result["text"])), [0, 0])
        self.assertEqual(list(map(len, result["twopass"])), [1, 0])

    def test_duplicate_detection(self):
        # One high-score duplicate precedes the second true positive in the AP ranking.
        predictions = {1: np.array([[0, 0, 8, 8, .9], [0, 0, 8, 8, .8], [12, 0, 20, 8, .7]])}
        scores = metrics(predictions, {1: [[0, 0, 8, 8], [12, 0, 8, 8]]}, .3)
        self.assertEqual(scores["MAE"], 1)
        self.assertAlmostEqual(scores["AP"], 100 * (51 + 50 * 2 / 3) / 101)
