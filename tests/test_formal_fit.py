from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from scripts.course import formal_fit as fit


def root(delta):
    return {"student_action": 0, "teacher_action": 1, "teacher": {"delta": delta}}


class FormalFitTests(unittest.TestCase):
    def test_every_pass_covers_every_root_in_shared_deterministic_batches(self):
        plan = fit.batch_plan(1912)
        self.assertEqual(plan, fit.batch_plan(1912))
        self.assertEqual(len(plan), 240)
        for start in range(0, 240, 60):
            batches = plan[start:start + 60]
            self.assertEqual([len(batch) for batch in batches], [32] * 59 + [24])
            self.assertEqual(sorted(i for batch in batches for i in batch), list(range(1912)))
        self.assertNotEqual(plan[:60], plan[60:120])

    def test_random_unique_roots_remain_matched(self):
        rows = [root(1 if i%13==0 else 0) for i in range(1912)]
        plan = fit.batch_plan(len(rows))
        labels = fit.targets(rows,plan,"RandomMatched")
        selected = set()
        for j in range(4):
            current = set()
            for batch,targets in zip(plan[60*j:60*(j+1)],labels[60*j:60*(j+1)]):
                active = {i for i,t in zip(batch,targets) if t != fit.IGNORE}
                self.assertEqual(len(active),sum(i%13==0 for i in batch))
                current.update(active)
            if j:
                self.assertEqual(selected,current)
            selected = current
        self.assertNotEqual(selected,set(range(0,len(rows),13)))

    def test_target_ablation_and_random_match_including_empty_batch(self):
        rows = [root(delta) for delta in (1, 0, -1, 0, 0)]
        plan = [[0, 1, 2], [3, 4], [4, 2, 1, 0, 3]]
        ignored = fit.IGNORE
        self.assertEqual(fit.targets(rows, plan, "AllTeacher")[0], [1, 1, 1])
        self.assertEqual(fit.targets(rows, plan, "MatchedTeacher")[0], [1, ignored, 1])
        self.assertEqual(fit.targets(rows, plan, "PositiveOnly")[0], [1, ignored, ignored])
        for arm in ("Signed", "SignedNorm"):
            self.assertEqual(fit.targets(rows, plan, arm)[0], [1, ignored, 0])
        random_targets = fit.targets(rows, plan, "RandomMatched")
        self.assertEqual(random_targets, fit.targets(rows, plan, "RandomMatched"))
        for actual, matched, batch in zip(random_targets, fit.targets(rows, plan, "MatchedTeacher"),
                                          plan, strict=True):
            self.assertEqual(len(actual), len(batch))
            self.assertEqual(actual.count(1), matched.count(1))
            self.assertEqual(set(actual), {ignored} if matched.count(1) == 0 else {ignored, 1})

    def test_ce_normalization_and_kl_on_abstentions(self):
        parent_logits = torch.tensor([[3., 2., -torch.inf], [2., 1., -torch.inf]])
        logits = torch.tensor([[3., 2., -torch.inf], [1., 2., -torch.inf]], requires_grad=True)
        labels = torch.tensor([1, fit.IGNORE])
        anchored = fit.loss(logits, parent_logits, torch.full_like(labels, fit.IGNORE), 1)
        full = fit.loss(logits, parent_logits, labels, 2)
        active = fit.loss(logits, parent_logits, labels, 1)
        self.assertGreater(float(anchored.detach()), 0)
        torch.testing.assert_close(active - anchored, 2 * (full - anchored))
        anchored.backward()
        self.assertGreater(float(logits.grad[1, 0].abs()), 0)
        self.assertTrue(logits.grad.isfinite().all())
        torch.testing.assert_close(logits.grad[:, 2], torch.zeros(2))
        with self.assertRaisesRegex(ValueError, "masked"):
            fit.loss(logits, parent_logits, torch.tensor([2, fit.IGNORE]), 1)

    def test_seed_panel_rejects_missing_unexpected_or_excluded_data(self):
        with TemporaryDirectory() as temp:
            source = Path(temp)
            games = source / "ScratchU" / "games"
            games.mkdir(parents=True)
            with patch.object(fit.check_causal, "check_game") as check:
                with self.assertRaisesRegex(ValueError, "missing"):
                    fit.load_cohort(source, "ScratchU", object)
                check.assert_not_called()
                for seed in fit.check_causal.COHORTS["ScratchU"][1]:
                    (games / str(seed)).mkdir()
                with self.assertRaisesRegex(ValueError, "unexpected \\['941110'\\]"):
                    fit.load_cohort(source, "ScratchU", object)
                check.assert_not_called()

    def test_arm_commit_and_signed_receipt_verification(self):
        arm = "ScratchUSigned"
        report = dict(arm=arm, identity="a" * 64, parent_sha256="b" * 64, version=1, updates=1,
                      samples_seen=3, ce_samples=2, ce_batches=1)
        weights = {"weight": torch.ones(1)}
        with TemporaryDirectory() as temp:
            path = Path(temp) / arm
            with patch.object(fit.softkl, "atomic_save", side_effect=RuntimeError("interrupted")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    fit.commit_arm(path, report, weights, {})
            self.assertFalse(path.exists())
            receipt = fit.commit_arm(path, report, weights, {})
            self.assertEqual(fit.require_verified(path, report), receipt)
            with self.assertRaisesRegex(ValueError, "receipt mismatch"):
                fit.require_verified(path, dict(report, identity="c" * 64))
            with (path / f"{arm}.pt").open("ab") as stream:
                stream.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "receipt mismatch"):
                fit.require_verified(path, report)
