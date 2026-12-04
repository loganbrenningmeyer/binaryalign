"""Regression tests for word pooling, truncation and teacher distillation."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import spacy
import torch
from omegaconf import OmegaConf
from transformers import BertConfig, BertModel, BertTokenizerFast

from binaryalign.inference.align import BinaryAlign
from binaryalign.models import BinaryAlignClassifier, BinaryAlignModel, WordPairStudent
from binaryalign.models.student import encode_pairs, pool_words
from binaryalign.tokenization import BinaryAlignTokenizer, Segmenter
from binaryalign.training.student import gold_targets, train_batch, train_student
from binaryalign.training.teacher_scores import ScoreCache, teacher_scores


class StudentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # -- Build a tiny local tokenizer and encoder so the tests run offline
        with tempfile.TemporaryDirectory() as folder:
            vocab = Path(folder) / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nbird\n##s\nsing\n")
            tokenizer = BertTokenizerFast(vocab_file=str(vocab))
            tokenizer.save_pretrained(folder)
            cls.tokenizer = BinaryAlignTokenizer(folder, max_length=10)

        cls.config = BertConfig(
            vocab_size=cls.tokenizer.vocab_size,
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
        )

    def test_word_means_ignore_special_tokens_and_missing_words(self):
        hidden = torch.tensor([[[9.0], [2.0], [4.0], [8.0]]])
        pooled, valid = pool_words(hidden, torch.tensor([[-1, 0, 0, 2]]), 3)
        self.assertEqual(pooled.flatten().tolist(), [3.0, 0.0, 8.0])
        self.assertEqual(valid.tolist(), [[True, False, True]])

    def test_one_pass_and_alignment_indices(self):
        model = WordPairStudent(BertModel(self.config))
        aligner = BinaryAlign(model, self.tokenizer)
        source, target = ["birds", "sing"], ["bird", "sing", "birds"]

        with patch.object(
            model.backbone, "forward", wraps=model.backbone.forward
        ) as forward:
            links, inverse = aligner.align_sentence_pair(source, target, threshold=0.0)
            self.assertEqual(forward.call_count, 1)

        self.assertEqual(links, {0: [0, 1, 2], 1: [0, 1, 2]})
        self.assertEqual(inverse, {0: [0, 1], 1: [0, 1], 2: [0, 1]})
        self.assertEqual(aligner.align_sentence_pair([], target), ({}, {}))

        # -- Padded words from a longer neighbor must never produce links
        inputs = encode_pairs(
            self.tokenizer, [source, ["birds"]], [target, ["bird"]], "cpu"
        )
        _, visible = model(*inputs)
        self.assertEqual(visible[1].nonzero().tolist(), [[0, 0]])

    def test_page_offsets_and_paragraph_spaces(self):
        model = WordPairStudent(BertModel(self.config))
        aligner = BinaryAlign(model, self.tokenizer)

        # -- The page path uses the tokenizer and its own punctuation splitter
        segmenter = Segmenter.__new__(Segmenter)
        segmenter.nlp = {"en": spacy.blank("en"), "fr": spacy.blank("fr")}

        source = "Birds sing.\n\nBirds sing."
        target = "Les oiseaux chantent.\n\nLes oiseaux chantent."
        with patch.object(self.tokenizer, "max_length", 32):
            page = aligner.align_text_pair(
                source, target, "en", "fr", segmenter, threshold=0.0
            )

        for side, original in ((page.src, source), (page.tgt, target)):
            recovered = "".join(
                word + space for word, space in zip(side.words, side.spaces)
            )
            self.assertEqual(recovered, original)

        self.assertEqual(page.align.src_to_tgt[3], [4, 5, 6, 7])
        self.assertEqual(page.align.tgt_to_src[7], [3, 4, 5])

    def test_teacher_truncation_cache_and_student_gradients(self):
        teacher = BinaryAlignModel(
            BertModel(self.config), BinaryAlignClassifier(8)
        ).eval()
        student = WordPairStudent(BertModel(self.config))
        source, target = ["sing"] * 8, ["birds", "sing"]
        scores = teacher_scores(teacher, self.tokenizer, source, target, chunk=2)
        self.assertTrue(np.isfinite(scores[0]).all())
        self.assertTrue(np.isnan(scores[-1]).all())

        row = {
            "src_words": source,
            "tgt_words": target,
            "alignment": [[0, 0]],
            "possible_alignment": [[0, 0], [1, 1]],
        }
        labels = gold_targets([row], (1, 8, 2), "ignore", "cpu")
        self.assertEqual(labels[0, 0, 0].item(), 1.0)
        self.assertEqual(labels[0, 1, 1].item(), -1.0)

        with closing(sqlite3.connect(":memory:")) as db:
            cache = ScoreCache(db, teacher, self.tokenizer, 2)
            cache.get(source, target)
            with patch.object(
                teacher, "forward", side_effect=AssertionError("cache miss")
            ):
                loss = train_batch(student, self.tokenizer, [row], "ignore", cache, 0.5)
                loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(student.head.source_projection.weight.grad)
        self.assertIsNotNone(student.backbone.embeddings.word_embeddings.weight.grad)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_direct_training_loads_pretrained_backbone_without_teacher(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            backbone = BertModel(self.config)
            backbone.save_pretrained(root)
            self.tokenizer.tokenizer.save_pretrained(root)
            row = {"src_words": ["bird"], "tgt_words": ["sing"], "alignment": [[0, 0]]}
            (root / "data.jsonl").write_text(json.dumps(row))
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"data": [{"rel_path": "data.jsonl"}]}))

            cfg = OmegaConf.load(
                Path(__file__).resolve().parents[1] / "configs/student.yml"
            )
            cfg.model.backbone = str(root)
            cfg.run.update(
                {
                    "initialization": "pretrained",
                    "runs_dir": folder,
                    "teacher_checkpoint": None,
                    "device": "cpu",
                }
            )
            cfg.data.train_manifest = cfg.data.valid_manifest = str(manifest)
            # -- Freeze the encoder via its learning rate so its weights can be
            #    compared exactly with the pretrained file after one training step.
            cfg.train.update({"epochs": 1, "teacher_weight": 0, "backbone_lr": 0})
            train_student(cfg)

            checkpoint = next(root.rglob("student-epoch-1.ckpt"))
            state = torch.load(checkpoint, weights_only=True)
            self.assertEqual(state["initialization"], "pretrained")
            self.assertTrue(
                torch.equal(
                    state["model"]["backbone.embeddings.word_embeddings.weight"],
                    backbone.embeddings.word_embeddings.weight,
                )
            )
            self.assertFalse(list(root.rglob("teacher-*.sqlite")))
