import unittest
from itertools import combinations
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from rbr_weight_fitter import RBRWeightFitter


class NoShuffle:
    def shuffle(self, values):
        pass


def example(prompt, label):
    return SimpleNamespace(convo_prompt=prompt, completion_label=label)


def fitter(examples):
    return RBRWeightFitter(
        feature_names=[],
        examples=examples,
        orderings={"better": ["worse"], "worse": []},
        completion_label_margin={"better": 3},
    )


class RbrOrderingTests(unittest.TestCase):
    def test_seeded_shuffle_matches_original_pair_generation(self):
        examples = [
            example("A", "worse"),
            example("B", "better"),
            example("A", "better"),
            example("B", "worse"),
            example("A", "better"),
            example("A", "worse"),
        ]
        expected = []
        for i1, i2 in combinations(range(len(examples)), 2):
            first, second = examples[i1], examples[i2]
            if first.convo_prompt != second.convo_prompt:
                continue
            if (
                first.completion_label == "better"
                and second.completion_label == "worse"
            ):
                expected.append([i1, i2, 3])
            elif (
                second.completion_label == "better"
                and first.completion_label == "worse"
            ):
                expected.append([i2, i1, 3])

        np.random.default_rng(73).shuffle(expected)
        with patch(
            "rbr_weight_fitter.np.random.default_rng",
            return_value=np.random.default_rng(73),
        ):
            actual = fitter(examples).get_orderings().tolist()

        self.assertEqual(actual, expected)

    @patch("rbr_weight_fitter.np.random.default_rng", return_value=NoShuffle())
    def test_groups_prompts_and_preserves_original_pair_order(self, _rng):
        examples = [
            example("A", "better"),
            example("B", "better"),
            example("A", "worse"),
            example("B", "worse"),
            example("A", "better"),
            example("A", "worse"),
        ]

        pairs = fitter(examples).get_orderings()

        self.assertEqual(pairs.dtype, torch.int64)
        self.assertEqual(
            pairs.tolist(),
            [[0, 2, 3], [0, 5, 3], [1, 3, 3], [4, 2, 3], [4, 5, 3]],
        )

    @patch("rbr_weight_fitter.np.random.default_rng", return_value=NoShuffle())
    def test_empty_comparisons_keep_integer_tensor_dtype(self, _rng):
        pairs = fitter([example("A", "better")]).get_orderings()

        self.assertEqual(pairs.dtype, torch.int64)
        self.assertEqual(pairs.numel(), 0)


if __name__ == "__main__":
    unittest.main()
