import unittest
from types import SimpleNamespace
from unittest.mock import patch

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
