import unittest
from unittest.mock import Mock, patch

import numpy as np

from binaryalign.training.sweep_eval import evaluate, pair_key


class MultilingualSelectionTests(unittest.TestCase):
    def test_overlap_in_either_direction(self):
        a = {"src_words": ["One", "bird"], "tgt_words": ["Un", "oiseau"]}
        b = {"src_words": ["un", "OISEAU"], "tgt_words": ["ONE", "bird"]}
        self.assertEqual(pair_key(a), pair_key(b))

    def test_selection_uses_filtered_macro_and_counts_missing_gold(self):
        def example(direction, overlap, score):
            return dict(
                direction=direction,
                overlap=overlap,
                score=score,
                src_words=["a"],
                tgt_words=["b"],
                alignment=[[0, 0]],
            )

        rows = [example("en-fr", False, 0.6) for _ in range(5)]
        rows += [example("fr-en", False, -np.inf), example("fr-en", True, 0.9)]
        with patch(
            "binaryalign.training.sweep_eval.probabilities",
            side_effect=lambda model, tokenizer, row: np.array([[row["score"]]]),
        ):
            result = evaluate(Mock(), None, rows, [0.1, 0.5, 0.8], "ignore")

        self.assertEqual(result["macro_f1"], 0.5)
        self.assertEqual(result["cutoff"], 0.5)
        self.assertEqual(result["directions"]["filtered"]["fr-en"], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(result["directions"]["historical"]["fr-en"][1], 2 / 3)
