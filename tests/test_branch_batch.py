import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.course import branch_batch


class FakeGame:
    def __init__(self, tokenizer, *, length=2, host_cap=False):
        self.seed = 42
        self.tokenizer = tokenizer
        self.host = object()
        self.frame = SimpleNamespace(n_actions=3)
        self.actions = []
        self.length = length
        self.host_cap = host_cap

    @property
    def done(self):
        return len(self.actions) == self.length

    @property
    def position(self):
        return {"floor": len(self.actions)}

    def fingerprint(self):
        return f"frame-{self.actions}"

    def sample(self, policy):
        assert self.actions and not self.done and policy.tokenizer is self.tokenizer
        return self.actions[0]

    def step(self, action):
        assert not self.done
        self.actions.append(action)

    def outcome(self, *, allow_cap_timeout=False):
        assert self.done and (allow_cap_timeout or not self.host_cap)
        return {"win": not self.host_cap, "floor": self.position["floor"], "cap_timeout": self.host_cap}


class BranchBatchTests(unittest.TestCase):
    def setUp(self):
        self.policy = SimpleNamespace(tokenizer=object())

    def branch(self, id, action, **kwargs):
        game = FakeGame(self.policy.tokenizer, **kwargs)
        return branch_batch.Branch(id, game, action, game.fingerprint())

    def test_batches_only_live_suffixes_and_keeps_duplicate_seed_branches(self):
        branches = [self.branch("early", 0, length=1), self.branch("natural", 1),
                    self.branch("host-cap", 2, host_cap=True), self.branch("suffix-cap", 0, length=3)]
        batch_widths = []

        def predict(policy, samples, *, replay=None):
            self.assertIs(policy, self.policy)
            batch_widths.append(len(samples))
            return [(SimpleNamespace(argmax=lambda a=a: (a + 1) % 3), None, None, None) for a in samples]

        with patch.object(branch_batch.vector, "_batch", side_effect=predict):
            rows = branch_batch.rollout(branches, self.policy, limit=2, verify_scalar=True)
        self.assertEqual(batch_widths, [3, 1, 1, 1])
        self.assertEqual([b.game.actions for b in branches], [[0], [1, 2], [2, 0], [0, 1]])
        self.assertEqual(list(rows), [b.id for b in branches])
        self.assertEqual(rows["natural"], dict(id="natural", seed="42", action=1, decisions=2,
                                               floor=2, win=True, cap_timeout=False, cap=None,
                                               fingerprint="frame-[1, 2]"))
        self.assertEqual(rows["early"]["decisions"], 1)
        for name, source in (("host-cap", "host"), ("suffix-cap", "suffix")):
            self.assertTrue(rows[name]["cap_timeout"])
            self.assertIsNone(rows[name]["win"])
            self.assertEqual(rows[name]["cap"], source)

    def test_rejects_invalid_start_before_stepping_any_game(self):
        valid = self.branch("good", 0)
        other = self.branch("other", 1)
        rejected = [
            branch_batch.Branch(valid.id, other.game, 1, other.fingerprint),
            branch_batch.Branch("shared", valid.game, 1, valid.fingerprint),
            branch_batch.Branch("drift", other.game, 1, "wrong"),
            branch_batch.Branch("illegal", other.game, 3, other.fingerprint),
        ]
        for branch in rejected:
            with self.subTest(id=branch.id), self.assertRaises(ValueError):
                branch_batch.rollout([valid, branch], self.policy, limit=2)
            self.assertEqual(valid.game.actions, [])
            self.assertEqual(other.game.actions, [])

    def test_scalar_parity_failure_does_not_step_the_mismatched_round(self):
        branches = [self.branch("left", 0), self.branch("right", 1)]

        def predict(policy, samples, *, replay=None):
            scores = SimpleNamespace(argmax=lambda: len(samples) - 1)
            return [(scores, None, None, None) for _ in samples]

        with patch.object(branch_batch.vector, "_batch", side_effect=predict):
            with self.assertRaisesRegex(RuntimeError, "scalar parity drift.*left"):
                branch_batch.rollout(branches, self.policy, limit=2, verify_scalar=True)
        self.assertEqual([branch.game.actions for branch in branches], [[0], [1]])
