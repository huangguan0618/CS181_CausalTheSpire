"""Deterministic audit fixtures, including variable width and near-tie fallback."""
from contextlib import contextmanager
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from counterspire.distill import fast_audit, stages

try:
    import torch
except ImportError:
    torch = None


class Game:
    def __init__(self, rt):
        self.rt = rt
        self.actions = []

    @property
    def position(self):
        return {"floor": len(self.actions) // 6}

    @property
    def done(self):
        return len(self.actions) == 67

    @property
    def frame(self):
        return SimpleNamespace(n_actions=self.sample(None).n_actions, gvals=[1])

    def fingerprint(self):
        return str(self.actions)

    def logits(self, policy):
        sample = self.sample(None)
        return output(sample, policy is self.rt.teacher)[:sample.n_actions]

    def policy_outputs(self, policy):
        raw = self.logits(policy)
        return dict(logits=torch.tensor([raw]), value=torch.tensor([.5]))

    def sample(self, policy):
        n = len(self.actions)
        return SimpleNamespace(step=n, n_actions=2 + n % 2)

    def step(self, a):
        self.actions.append(a)

    def outcome(self):
        return dict(win=any(self.actions), floor=self.position["floor"])


def output(sample, teacher):
    return [0., (.0001 if sample.step == 2 else 1.) if teacher else -1., -3.]


class Runtime:
    character = "IRONCLAD"
    ascension = 10
    provenance = {"game": "synthetic"}
    same_observation = True

    def __init__(self):
        tok = object()
        self.student = SimpleNamespace(tokenizer=tok)
        self.teacher = SimpleNamespace(tokenizer=tok, batch=list, net=self.net)
        self.calls = []

    @contextmanager
    def open(self, seed):
        yield Game(self)

    def rows(self, samples):
        self.calls.append(len(samples))
        answers = []
        for sample in samples:
            row = output(sample, True)
            if sample.step == 2 and len(samples) > 1:
                row[1] = -.0001
            if sample.n_actions == 2:
                row[2] = 99.  # padding cannot participate in the decision
            answers.append(row)
        return answers

    def net(self, samples):
        return {"logits": torch.tensor(self.rows(samples))}


class FastAuditTest(unittest.TestCase):
    def test_scan_matches_scalar(self):
        rt = Runtime()
        opts = dict(max_nodes_per_seed=8, sample_seed=2401, max_decisions=70)
        expected, runs = stages.collect(rt, [1], **opts)
        with patch.object(fast_audit, "_teacher_rows", side_effect=lambda _, rows: rt.rows(rows)):
            actual, actual_runs = fast_audit.collect(rt, [1], **opts)
        self.assertEqual(rt.calls, [64, 1, 3])
        self.assertEqual(runs, actual_runs)
        self.assertEqual(actual, [{k: ref[k] for k in row} for ref, row in zip(expected, actual, strict=True)])
        actual[0]["replay_hashes"][0] = "corrupt"
        with self.assertRaisesRegex(RuntimeError, "replay drift"):
            with stages.replay(rt, actual[0]):
                pass

    def test_invalid_modes(self):
        rt = Runtime()
        rt.same_observation = False
        with self.assertRaises(ValueError):
            fast_audit.collect(rt, [1], max_nodes_per_seed=8, sample_seed=2401, max_decisions=70)
        for row in ([-float("inf"), 0.], [0.], [1., float("nan")]):
            with self.assertRaises(ValueError):
                fast_audit._scores(row, 2, [1., 0.])

    @unittest.skipIf(torch is None, "requires CPU torch")
    def test_replay_identical(self):
        from scripts.distill import cf_audit
        schema = SimpleNamespace(G=SimpleNamespace(KIND=0),
                                 Kind=SimpleNamespace(COMBAT=1, CARD_SELECT=2))
        with patch.dict(sys.modules, {"spire": SimpleNamespace(schema=schema), "spire.schema": schema}):
            rt = Runtime()
            reference = cf_audit.one(rt, 1)
            self.assertEqual(fast_audit.one(rt, 1), reference)
            self.assertEqual(len(reference["nodes"]), 8)
            self.assertTrue(all(node["delta"] == 1 for node in reference["nodes"]))
            def wrong_teacher(samples):
                return {"logits": torch.tensor([[0., -1., 1.]] * len(samples))}
            rt.teacher.net = wrong_teacher
            with self.assertRaisesRegex(ValueError, "actions/support changed"):
                fast_audit.one(rt, 1)
