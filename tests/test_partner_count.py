"""Regression checks for partner counts, gold-masked ranking and checkpoint I/O."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from omegaconf import OmegaConf
from transformers import BertConfig, BertModel, BertTokenizerFast

from binaryalign.models.partner_count import competitor_gap
from binaryalign.models.student import WordPairStudent
from binaryalign.train import main as train
from binaryalign.training.evaluate_partner_count import main as evaluate
from binaryalign.training.partner_count import count_targets, load_model, ranking_loss

ROOT = Path(__file__).resolve().parents[1]


class PartnerCountTests(unittest.TestCase):
    def test_rank_uses_only_reliable_negatives(self):
        scores = torch.tensor([[[1.0, 4.0, 2.0, -1.0, 20.0]]], requires_grad=True)
        gold = torch.tensor([[[1, 1, 0, 0, -1]]])
        loss = ranking_loss(scores, gold, torch.ones_like(gold).bool(), 1)
        expected = torch.stack(
            [
                torch.logsumexp(torch.tensor([0.0, 2.0 - p, -1.0 - p]), 0)
                for p in (1.0, 4.0)
            ]
        ).mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertEqual(scores.grad[0, 0, 4], 0)
        self.assertTrue(torch.isfinite(scores.grad).all())

    def test_padding_ties_and_incomplete_counts(self):
        values = torch.tensor([[[2.0, 2.0, 100.0], [1.0, 2.0, 3.0]]])
        mask = torch.tensor([[[True, True, False], [True, False, False]]])
        torch.testing.assert_close(
            competitor_gap(values, mask), torch.zeros_like(values)
        )
        labels = torch.tensor([[[1, -1, 0], [1, 0, 0]]])
        _, complete = count_targets([{"words": ["a", "b"]}], labels, mask, "words")
        self.assertFalse(complete.any())

    def test_training_resume_and_evaluation_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vocab = root / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nb\nc\n")
            tokenizer = BertTokenizerFast(vocab_file=str(vocab))
            tokenizer.add_special_tokens(
                {"additional_special_tokens": ["<ws>", "</ws>"]}
            )
            tokenizer.save_pretrained(root)
            config = BertConfig(
                vocab_size=len(tokenizer),
                hidden_size=8,
                num_attention_heads=2,
                num_hidden_layers=1,
                intermediate_size=16,
            )
            config.save_pretrained(root)
            base = WordPairStudent(BertModel(config), 5).eval()
            initial = {
                "architecture": "word_pair_student",
                "projection_dim": 5,
                "model": base.state_dict(),
                "threshold": 0.725,
            }
            torch.save(initial, root / "initial.ckpt")
            from binaryalign.tokenization import BinaryAlignTokenizer
            from binaryalign.training.partner_count import batch_inputs

            tok = BinaryAlignTokenizer(str(root))
            upgraded = load_model(initial, str(root), tok, upgrade=True).eval()
            inputs = batch_inputs(
                tok, [{"src_words": ["a"], "tgt_words": ["a", "b"]}], "cpu"
            )
            torch.testing.assert_close(
                base(*inputs)[0], upgraded(*inputs)[0], atol=0, rtol=0
            )
            cfg = OmegaConf.load(ROOT / "configs/partner_count.yml")
            cfg.model.backbone = str(root)
            cfg.run.update(
                {
                    "runs_dir": tmp,
                    "student_checkpoint": str(root / "initial.ckpt"),
                    "device": "cpu",
                }
            )
            cfg.train.epochs = 1
            for split, word in [("train", "a"), ("valid", "b"), ("test", "c")]:
                row = {
                    "src_words": [word, "a"],
                    "tgt_words": ["b", "c"],
                    "alignment": [[0, 0], [0, 1], [1, 1]],
                }
                shard = root / f"{split}.jsonl"
                shard.write_text((json.dumps(row) + "\n") * 3)
                manifest = root / f"{split}.json"
                manifest.write_text(
                    json.dumps(
                        {
                            "data": [
                                {
                                    "rel_path": shard.name,
                                    "supervision": "gold",
                                    "src_lang": "en",
                                    "tgt_lang": "fr",
                                }
                            ]
                        }
                    )
                )
                cfg.data[f"{split}_manifest"] = str(manifest)
            path = root / "cfg.yml"
            folder = root / cfg.run.name / "training/checkpoints"
            for epoch in (1, 2):
                cfg.train.epochs = epoch
                OmegaConf.save(cfg, path)
                with patch.object(sys, "argv", ["train", "--config", str(path)]):
                    train()
                cfg.run.resume = str(folder / f"student-epoch-{epoch}.ckpt")
            output = root / "metrics.json"
            with patch.object(
                sys,
                "argv",
                [
                    "eval",
                    "--config",
                    str(path),
                    "--checkpoint",
                    cfg.run.resume,
                    "--joined",
                    "--output",
                    str(output),
                ],
            ):
                evaluate()
            result = json.loads(output.read_text())[cfg.run.resume]
            self.assertEqual(result["original"]["overall"]["counts"]["pairs"], 6)
            self.assertEqual(result["joined_triples"]["overall"]["counts"]["pairs"], 2)
            self.assertIn(
                "target_multi", result["original"]["overall"]["exact_partner_set"]
            )

            experiment = root / "comparison"
            subprocess.run(
                [
                    "bash",
                    str(ROOT / "scripts/compare_partner_count.sh"),
                    "--config",
                    str(path),
                    "--output",
                    str(experiment),
                    "--epochs",
                    "1",
                ],
                env={**os.environ, "BINARYALIGN_PYTHON": sys.executable},
                check=True,
                capture_output=True,
                text=True,
            )
            comparison = json.loads((experiment / "comparison.json").read_text())
            self.assertEqual(len(comparison), 3)
            for arm in comparison.values():
                self.assertEqual(arm["original"]["overall"]["counts"]["pairs"], 6)
            self.assertIn("Δ vs continued", (experiment / "report.md").read_text())
            subprocess.run(
                [
                    "bash",
                    str(ROOT / "scripts/analyze_partner_count.sh"),
                    str(experiment),
                ],
                env={**os.environ, "BINARYALIGN_PYTHON": sys.executable},
                check=True,
            )
            analysis = json.loads(
                (experiment / "checkpoint-analysis/analysis.json").read_text()
            )
            for arm in analysis.values():
                self.assertTrue(arm["candide"])
                self.assertGreater(arm["validation_multi_links"], 0)
                counts = arm["original"]["overall"]["counts"]
                outcomes = ("exact", "missing_only", "extra_only", "both")
                for side in ("source", "target"):
                    self.assertEqual(
                        counts[f"{side}_multi_words"],
                        sum(counts.get(f"{side}_multi_{k}", 0) for k in outcomes),
                    )
            subprocess.run(
                [
                    "bash",
                    str(ROOT / "scripts/diagnose_missing_partners.sh"),
                    str(experiment),
                ],
                env={**os.environ, "BINARYALIGN_PYTHON": sys.executable},
                check=True,
            )
            diagnosis = json.loads(
                (experiment / "missing-partners-matched/summary.json").read_text()
            )
            for key, counts in diagnosis.items():
                split, side = key.split("/")
                for model, metric in [
                    ("Selected student", "selected_exact"),
                    ("Partner-count student", "partner_exact"),
                ]:
                    expected = analysis[model][split]["overall"]["counts"]
                    self.assertEqual(
                        counts[metric], expected.get(f"{side}_multi_exact", 0)
                    )
                    self.assertEqual(
                        counts["eligible"], expected[f"{side}_multi_words"]
                    )

            subprocess.run(
                ["bash", str(ROOT / "scripts/sweep_residual.sh"), str(experiment)],
                env={**os.environ, "BINARYALIGN_PYTHON": sys.executable},
                check=True,
            )
            sweep = json.loads((experiment / "residual-sweep/results.json").read_text())
            full = sweep["strengths"]["1.0"]
            prior = analysis["Partner-count student"]
            self.assertEqual(full["threshold"], prior["cutoffs"]["matched"])
            self.assertEqual(full["joined_triples"], prior["joined_triples"])

            subprocess.run(
                [
                    "bash",
                    str(ROOT / "scripts/train_frozen_partner.sh"),
                    str(experiment),
                ],
                env={**os.environ, "BINARYALIGN_PYTHON": sys.executable},
                check=True,
            )
            (frozen_dir,) = experiment.glob("frozen-base-*")
            report = json.loads((frozen_dir / "results.json").read_text())
            frozen_state = torch.load(report["checkpoint"], weights_only=True)["model"]
            for name, value in initial["model"].items():
                torch.testing.assert_close(frozen_state[name], value, rtol=0, atol=0)
            self.assertTrue(frozen_state["adjustment.2.weight"].ne(0).any())
            baseline = analysis["Selected student"]["original"]["overall"]
            frozen = report["strengths"]["0.0"]["original"]["overall"]
            self.assertEqual(baseline["exact_partner_set"], frozen["exact_partner_set"])
            self.assertEqual(baseline["f1"], frozen["f1"])

            subprocess.run(
                [
                    "bash",
                    str(ROOT / "scripts/compare_targeted.sh"),
                    str(experiment),
                    "--epochs",
                    "1",
                ],
                env={**os.environ, "BINARYALIGN_PYTHON": sys.executable},
                check=True,
            )
            (targeted_dir,) = experiment.glob("targeted-*")
            results = json.loads((targeted_dir / "results.json").read_text())
            self.assertEqual(len(results), 6)
            for arm in results.values():
                metrics = arm["original"]["matched"]
                self.assertEqual(metrics["overall"]["counts"]["pairs"], 6)
                self.assertLessEqual(
                    metrics["paired"]["missed_sure_recovered"],
                    metrics["paired"]["previously_missed_sure"],
                )
            self.assertEqual(
                results["selected"]["original"]["matched"]["paired"][
                    "src_exact_broken"
                ],
                0,
            )

            subprocess.run(
                [
                    "bash",
                    str(ROOT / "scripts/compare_preservation.sh"),
                    str(experiment),
                ],
                env={**os.environ, "BINARYALIGN_PYTHON": sys.executable},
                check=True,
            )
            (preserved_dir,) = targeted_dir.glob("preservation-*")
            preserved = json.loads((preserved_dir / "results.json").read_text())
            self.assertEqual(set(preserved), {"selected", "targeted", "preservation"})
            self.assertEqual(
                preserved["targeted"]["original"], results["targeted"]["original"]
            )

    def test_preservation_masks_and_class_balance(self):
        from binaryalign.training.targeted import preservation_loss

        z = torch.zeros((1, 7), requires_grad=True)
        probs = torch.tensor([[0.95, 0.05, 0.05, 0.99, 0.04, 0.51, 0.99]])
        labels = torch.tensor([[1, 0, 0, 0, 1, 1, -1]])
        loss = preservation_loss(z, probs, labels, torch.ones_like(labels).bool(), 0.9)
        loss.backward()
        torch.testing.assert_close(
            z.grad, torch.tensor([[-0.225, 0.1125, 0.1125, 0, 0, 0, 0]])
        )

    def test_other_context_and_targeted_loss(self):
        from binaryalign.models.word_aware import other_context
        from binaryalign.training.targeted import mined_loss, targeted_epoch

        scores = torch.tensor([[[5.0, 2.0, 8.0]]], requires_grad=True)
        mask = torch.tensor([[[True, True, False]]])
        values = torch.tensor([[[1.0], [3.0], [7.0]]])
        ctx = other_context(scores, mask, values)
        torch.testing.assert_close(ctx[0, 0, :2, 0], torch.tensor([3.0, 1.0]))
        ctx.sum().backward()
        self.assertTrue(scores.grad.isfinite().all())
        self.assertAlmostEqual(
            float(mined_loss(scores, mask, True).detach()),
            float(torch.nn.functional.softplus(torch.tensor(-2.0))),
        )
        rows = [
            {
                "direction": "x-y",
                "src_words": [str(i)],
                "tgt_words": ["a", "b"],
                "alignment": [[0, 0], [0, 1]],
            }
            for i in range(12)
        ]
        batch = targeted_epoch(rows, 42)
        self.assertEqual(len(batch), len(rows))
        self.assertEqual(sum("source_blocks" in r for r in batch), 3)

    def test_scaled_logits(self):
        from binaryalign.training.sweep_residual import scaled_logits

        base = torch.tensor([-2.0, 3.0])
        final = torch.tensor([2.0, 1.0])
        for alpha, expected in [
            (0, base),
            (0.25, torch.tensor([-1.0, 2.5])),
            (1, final),
        ]:
            torch.testing.assert_close(scaled_logits(base, final, alpha), expected)

    def test_missing_partner_trace(self):
        from collections import Counter

        from binaryalign.training.diagnose_missing_partners import inspect_word

        gold = torch.tensor([True, True, False])
        counts = Counter()
        result = inspect_word(
            ["a"],
            ["x", "y", "z"],
            0,
            gold,
            torch.tensor([6.0, 2.0, -2.0]),
            torch.tensor([6.0, -1.0, -2.0]),
            torch.tensor([0.0, 4.0, 1.0, 0.0]),
            gold,
            0.5,
            counts,
        )
        self.assertEqual(result["missing"][0]["final_rank"], 2)
        self.assertEqual(result["missing"][0]["delta"], -3.0)
        for key in ("regressed_under", "fully_separated", "residual_flipped"):
            self.assertEqual(counts[key], 1)
