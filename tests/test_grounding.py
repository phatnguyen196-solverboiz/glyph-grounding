"""Tests for split semantics, intervention construction, and model math."""

from pathlib import Path
import tempfile
import unittest

import torch

from glyph_grounding.data import CELLS, COLORS, DIRECTIONS, INTERIOR, OFFSETS, SEEN, SHAPES, UNSEEN, command, encode_command, make_panels, query_rows
from glyph_grounding.experiment import evaluate, metric_summary, train
from glyph_grounding.model import VARIANTS, GlyphNet, objective
from glyph_grounding.report import write_report


class GroundingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_blocked_pairs_and_unique_queried_tiles(self):
        self.assertFalse(set(SEEN) & set(UNSEEN))
        self.assertEqual(len(SEEN) + len(UNSEEN), len(COLORS) * len(SHAPES))
        for split, permitted in (("train", SEEN), ("seen", SEEN), ("unseen", UNSEEN)):
            panels = make_panels(split, 32, 1247)
            self.assertLessEqual(set(panels.pairs.flatten().tolist()), set(permitted))
            self.assertLessEqual(set(panels.positions.flatten().tolist()), set(INTERIOR))
            for column in range(2):
                occurrences = (panels.tile_pairs == panels.pairs[:, column:column + 1]).sum(-1)
                self.assertTrue(torch.equal(occurrences, torch.ones_like(occurrences)))

    def test_board_seeds_are_independent_and_repeatable(self):
        train_data = make_panels("train", 8, 17)
        seen_data = make_panels("seen", 8, 17)
        self.assertTrue(torch.equal(train_data.pixels, make_panels("train", 8, 17).pixels))
        self.assertFalse((train_data.pixels == seen_data.pixels).flatten(1).all(dim=1).any())

    def test_every_query_follows_the_cardinal_oracle(self):
        panels = make_panels("unseen", 5, 81)
        _, words, anchor, target = query_rows(panels, torch.arange(40))
        self.assertTrue(torch.equal(target - anchor, torch.tensor(OFFSETS)[words[:, 2]]))
        for tokens in words:
            pair = 4 * int(tokens[0]) + int(tokens[1])
            self.assertTrue(torch.equal(encode_command(command(pair, int(tokens[2]))), tokens))
        with self.assertRaises(ValueError):
            encode_command("Select the rose tile next to the bars")

    def test_swap_changes_only_two_crops(self):
        panels = make_panels("unseen", 9, 65)
        swap = panels.swapped()
        mask = torch.zeros(9, CELLS, dtype=torch.bool).scatter_(1, panels.positions, True)
        self.assertTrue(torch.equal(swap[~mask], panels.pixels[~mask]))
        ids = torch.arange(9)
        first, second = panels.positions.unbind(1)
        self.assertTrue(torch.equal(swap[ids, first], panels.pixels[ids, second]))
        self.assertTrue(torch.equal(swap[ids, second], panels.pixels[ids, first]))
        self.assertTrue(torch.all(swap[mask].ne(panels.pixels[mask]).flatten(1).any(1)))

    def test_models_normalize_target_distributions_and_receive_gradients(self):
        panels = make_panels("train", 7, 19)
        ids, words, anchor, target = query_rows(panels, torch.arange(7) * 8)
        for key in VARIANTS:
            model = GlyphNet(key)
            target_prob, anchor_logits = model(panels.pixels[ids], words)
            self.assertEqual(tuple(target_prob.shape), (7, CELLS))
            self.assertTrue(torch.allclose(target_prob.exp().sum(-1), torch.ones(7), atol=1e-6))
            objective(target_prob, anchor_logits, target, anchor, key).backward()
            self.assertTrue(torch.isfinite(model.vision[0].weight.grad).all())
            self.assertGreater(float(model.words.weight.grad.abs().sum()), 0)

    def test_joint_metrics_require_both_control_and_intervention(self):
        target = torch.arange(8)
        swapped = target.roll(4)
        predicted = target.clone()
        predicted[0] = 11
        swapped_predicted = swapped.clone()
        swapped_predicted[1] = 0
        log_prob = torch.zeros(8, CELLS).log_softmax(-1)
        results = metric_summary(target, predicted, target, target, swapped, swapped_predicted, log_prob)
        self.assertEqual(results["swap_joint_fidelity"], {"correct": 6, "total": 8})
        self.assertEqual(results["opposite_direction_joint"], {"correct": 3, "total": 4})
        self.assertEqual(results["whole_board_accuracy"], {"correct": 0, "total": 1})

    def test_training_checkpoint_and_portable_report(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "glyph.pt"
            report = Path(directory) / "index.html"
            train(seed=11, steps=2, board_count=5, output=checkpoint)
            restored = torch.load(checkpoint, map_location="cpu", weights_only=True)
            result = evaluate(restored, 2)
            self.assertEqual(result["splits"]["unseen"]["methods"]["anchor_aux"]["target_accuracy"]["total"], 16)
            write_report(result, report)
            markup = report.read_text(encoding="utf-8")
            self.assertIn("oracle_anchor_target_accuracy", markup)
            self.assertNotIn("__GLYPH_RESULTS__", markup)
            alternate_seed = {**restored, "config": {**restored["config"], "seed": 12}}
            original = evaluate(restored, 2, panel_seed=9001)
            alternate = evaluate(alternate_seed, 2, panel_seed=9001)
            different = evaluate(restored, 2, panel_seed=9002)
            self.assertEqual(original["panel_seed"], 9001)
            for split in ("seen", "unseen"):
                digest = original["splits"][split]["panel_sha256"]
                self.assertEqual(digest, alternate["splits"][split]["panel_sha256"])
                self.assertNotEqual(digest, different["splits"][split]["panel_sha256"])
            self.assertEqual(original["examples"], alternate["examples"])


if __name__ == "__main__":
    unittest.main()
