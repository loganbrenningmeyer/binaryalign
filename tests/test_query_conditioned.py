import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from binaryalign.models.query_conditioned import MODES, QueryHead, restore_query_student
from binaryalign.models.student import WordPairStudent
from binaryalign.training.query_analysis import choose, evaluate
from binaryalign.training.query_run import Batch


class QueryTests(unittest.TestCase):
    def test_illustrated_math(self):
        head = QueryHead(3, 64)
        self.assertEqual(sum(p.numel() for p in QueryHead().parameters()), 147584)
        s = torch.tensor([[[1.0, 1, 0], [0, 0, 1], [0, 0, -1]]])
        t = torch.tensor([[[1.0, 0, 0], [0, 0, 1], [0, 0, -1], [0, 1, 0]]])
        mask = torch.ones(1, 3, 4, dtype=torch.bool)
        self.assertEqual(head(s, t, mask).abs().max(), 0)
        with torch.no_grad():
            for layer, values in [
                (head.query, [[1, 1, 0], [0, 1, 1]]),
                (head.key, [[4, 4, 0], [0, 0, 2]]),
                (head.value, [[1, 0, 0], [0, 1, 1]]),
            ]:
                layer.weight.zero_()
                layer.weight[:2] = torch.tensor(values)
            head.bias[1] = -0.25
            head.readout.weight[0, :2] = torch.tensor([0.5, 1.0])
        self.assertAlmostEqual(head(s, t, mask)[0, 0, 3].item(), 1.1749825, places=5)
        torch.testing.assert_close(head(s, t, mask), head(t, s, mask.mT).mT)

    def test_mask_gradient_and_reload(self):
        for mode in MODES:
            head = QueryHead(4, 8, mode)
            s, t = torch.randn(2, 3, 4), torch.randn(2, 2, 4)
            m = torch.ones(2, 3, 2, dtype=torch.bool)
            m[1] = False
            m[0, :, 1] = False
            self.assertEqual(head(s, t, m).abs().max(), 0)
            with torch.no_grad():
                head.readout.weight.fill_(0.2)
            z = head(s, t, m)
            self.assertEqual(z[~m].abs().max(), 0)
            torch.testing.assert_close(z, head(t, s, m.mT).mT)
            torch.testing.assert_close(
                z[:1, :, :1], head(s[:1], t[:1, :1], m[:1, :, :1])
            )
            z.sum().backward()
            self.assertTrue(torch.isfinite(head.query.weight.grad).all())
            base = nn.Linear(4, 4)
            base.config = SimpleNamespace(hidden_size=4)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "head.pt"
                torch.save(
                    {
                        "mode": mode,
                        "width": 8,
                        "head": head.state_dict(),
                        "cutoffs": {"fixed": 0.725},
                    },
                    path,
                )
                restored, _ = restore_query_student(WordPairStudent(base, 2), path)
                restored.train()
                self.assertFalse(restored.backbone.training)
                self.assertFalse(
                    any(p.requires_grad for p in restored.head.parameters())
                )
                torch.testing.assert_close(z, restored.correction(s, t, m))

    def test_other_candidate_changes_only_attention_context(self):
        # Hold both endpoints fixed and change another candidate.
        x = torch.tensor([[[1.0]]])
        y = torch.tensor([[[0.0], [0.0]]])
        mask = torch.ones(1, 1, 2, dtype=torch.bool)
        for mode in MODES:
            head = QueryHead(1, 1, mode)
            with torch.no_grad():
                for layer in (head.query, head.key, head.value):
                    layer.weight.fill_(1)
            before = head.hidden(x, y, mask)
            after = head.hidden(x, torch.tensor([[[0.0], [1.0]]]), mask)
            changed = after[0, 0, 0, 0] > before[0, 0, 0, 0]
            self.assertEqual(
                bool(changed), mode in ("attention", "pair_attention", "fusion")
            )

    def test_paired_metrics(self):
        rows = [
            {
                "src_words": ["a", "b", "c"],
                "tgt_words": ["x", "y", "z", "d"],
                "alignment": [(0, 0), (0, 1), (1, 2)],
                "direction": "a-b",
            }
        ]
        y = torch.tensor([[[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]])
        z = y.float() * 8 - 4
        b = Batch(rows, None, None, y >= 0, z, y, 0.725)
        cut, score, target = choose([b], [z], 0.725)
        self.assertEqual((score, target), (1.0, 1.0))
        new = z.clone()
        new[0, 0, 1] = -5
        new[0, 2, 2] = 6
        c = evaluate([b], [new], cut)["fixed"]["overall"]["counts"]
        self.assertEqual(c["strict_broken"], 1)
        self.assertEqual(c["source_null_broken"], 1)
        self.assertEqual(c["src_exact_broken"], 1)
        self.assertEqual(c["source_multi_ordered"], 0)
