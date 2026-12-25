"""Regression tests for Soft-KL storage, sampling and objectives."""

from pathlib import Path
from contextlib import nullcontext
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import torch
except ImportError:
    torch = None

if torch is not None:
    from counterspire.distill import parallel, softkl, softkl_training, stages
    from scripts.distill import run_softkl


@unittest.skipIf(torch is None, "Soft-KL tests require numpy and torch")
class SoftKLTests(unittest.TestCase):
    def test_teacher_cli_uses_fresh_seeds_and_rollout_policy(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "teacher"
            with (patch("sys.argv", ["run_softkl", "--workspace", tmp, "--out", str(out),
                                     "--rollout-policy", "teacher", "--collect-only"]),
                  patch.object(run_softkl.runtime, "sha256", return_value="digest"),
                  patch.object(run_softkl, "collect") as collect):
                run_softkl.main()
            _, _, protocol, args = collect.call_args.args
            self.assertEqual(protocol["rollout_policy"], "teacher")
            self.assertEqual(args.collect_seeds, list(range(31001, 31401)))
            self.assertTrue(set(args.collect_seeds).isdisjoint(args.eval_seeds))

        student = torch.tensor([3., -torch.inf, 1.])
        raw = torch.tensor([0., 3., 2.])
        teacher = torch.tensor([0., 3., 2.])
        self.assertEqual(softkl.rollout_action(student, teacher, raw, "teacher"), (2, True))
        self.assertEqual(softkl.rollout_action(student, teacher, raw, "student"), (0, False))
        teacher[1] = -torch.inf
        self.assertEqual(softkl.rollout_action(student, teacher, raw, "teacher"), (2, False))
        teacher[[0, 2]] = -torch.inf
        teacher[1] = 3.
        self.assertEqual(softkl.rollout_action(student, teacher, raw, "teacher"), (2, True))

    def test_merge_collection_journals_and_reject_overlap(self):
        protocol = {"format": softkl.FORMAT, "checkpoints": {"student": "hash"}}
        with TemporaryDirectory() as tmp:
            directories = [Path(tmp) / str(i) for i in (1, 2)]
            for seed, directory in enumerate(directories, 1):
                directory.mkdir()
                shard = directory / "seed.pt"
                shard.write_bytes(b"shard")
                row = dict(key=str(seed), seed=str(seed), shard=shard.name, bytes=5, decisions=3)
                parallel.write_manifest(directory / "collect.jsonl", row)
                parallel.write_manifest(directory / "collect.manifest.json",
                                        {"keys": [str(seed)], "protocol": protocol})
            pools = softkl_training.read_collections(directories, protocol, [3])
            self.assertEqual(list(pools), directories)
            self.assertEqual([row["seed"] for rows in pools.values() for row in rows], ["1", "2"])
            with self.assertRaisesRegex(ValueError, "overlapping seed"):
                softkl_training.read_collections(directories, protocol, [2])
            with self.assertRaisesRegex(ValueError, "overlapping seed"):
                softkl_training.read_collections(directories * 2, protocol, [])

    def test_ema_tracks_optimizer_updates_and_round_trips(self):
        net = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            net.weight.fill_(1)
        ema = softkl_training.make_ema(net, 0.995)
        ema.update_parameters(net)
        with torch.no_grad():
            net.weight.fill_(3)
        ema.update_parameters(net)
        torch.testing.assert_close(ema.module.weight, torch.full_like(net.weight, 1.01))
        restored = softkl_training.make_ema(net, 0.995)
        restored.load_state_dict(ema.state_dict())
        restored.update_parameters(net)
        torch.testing.assert_close(restored.module.weight, torch.full_like(net.weight, 1.01995))

    def test_hybrid_scheduler_hits_peak_and_final_lr(self):
        config = softkl_training.HYBRID_CONFIG
        param = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.AdamW([param], lr=config["lr"])
        scheduler = softkl_training.build_scheduler(optimizer, 40, config)
        lrs = []
        for _ in range(40):
            lrs.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(lrs[0], 1e-5)
        self.assertAlmostEqual(lrs[4], 2e-4)
        self.assertAlmostEqual(lrs[-1], 1e-5)

    def test_hybrid_weights_keep_consensus_and_boost_first_act_macros(self):
        kl = np.array([0., 0.1, 1., 1., 1., 100.])
        macro = np.array([True, True, False, True, True, True])
        act = np.array([0, 1, 0, 1, 0, 0])
        disagree = np.array([False, False, True, True, True, True])
        weights = softkl_training.hybrid_weights(kl, macro, act, disagree)
        np.testing.assert_array_equal(weights[:2], [1., 1.])
        self.assertTrue(np.all(np.diff(weights[2:]) > 0))
        self.assertLessEqual(weights.max(), 3.)

    def test_eval_cap_records_loss_and_natural_finish_at_limit(self):
        class Game:
            def __init__(self, finishes):
                self.done = False
                self.position = {"floor": 42}
                self.finishes = finishes

            def logits(self, policy):
                return [1.]

            def step(self, action):
                self.done = self.finishes

            def outcome(self):
                return {"win": True, "floor": 43}

        for finishes in (False, True):
            runtime = SimpleNamespace(open=lambda seed: nullcontext(Game(finishes)))
            row = stages.evaluate_policy(runtime, 20284, object(), 1, record_cap_timeout=True)
            self.assertEqual(row, {"seed": "20284", "win": finishes,
                                   "floor": 43 if finishes else 42, "cap_timeout": not finishes})

    def test_compact_shard_round_trip(self):
        rows = 128
        block = SimpleNamespace(types=np.ones(rows, dtype=np.int8),
                                raw=np.zeros((rows, 64), dtype=np.int16),
                                rel=np.full((rows, 3), -1, dtype=np.int16),
                                edges=np.zeros((0, 3), dtype=np.int16),
                                cond=np.zeros((2, 6), dtype=np.int16),
                                counts=np.array([[60, 0, 0, 4], [60, 0, 0, 4]]),
                                history=np.zeros((2, 128), dtype=np.int16),
                                ban_cards=None, edge0=np.zeros(3, dtype=np.int64))
        legal = torch.tensor([[True, False], [True, True]])
        payload = {"version": softkl.FORMAT, "block": softkl.pack_block(block),
                   "run": {"seed": "30001", "decisions": 2, "win": False, "floor": 5},
                   "meta": {"floor": torch.tensor([1, 5], dtype=torch.int16)},
                   "legal": legal, "student": torch.zeros((2, 2), dtype=torch.float16)}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "seed-30001.pt"
            size = softkl.atomic_save(path, payload, compressed=True)
            self.assertLess(size, block.raw.nbytes)
            restored = softkl.load_shard(path)
            self.assertEqual(restored["run"], payload["run"])
            self.assertTrue(torch.equal(restored["legal"], legal))
            for key, value in payload["block"].items():
                if value is not None:
                    self.assertTrue(torch.equal(value, restored["block"][key]))
                else:
                    self.assertIsNone(restored["block"][key])

    def test_legal_support_kl_and_gradient(self):
        student = torch.tensor([[0.2, -0.7, 80., 0.4]], requires_grad=True)
        teacher = torch.tensor([[0.8, -0.1, 90., -torch.inf]])
        legal = torch.tensor([[True, True, False, True]])
        temp = 1.3
        actual = softkl.kl_rows(student, teacher, legal, temp)
        student_prob = (student[0, [0, 1, 3]] / temp).softmax(0).detach()
        teacher_prob = (teacher[0, :2] / temp).softmax(0)
        expected = (teacher_prob * (teacher_prob.log() - student_prob[:2].log())).sum()
        torch.testing.assert_close(actual[0], expected)
        actual.sum().backward()
        expected_grad = (student_prob - torch.cat((teacher_prob, torch.zeros(1)))) / temp
        torch.testing.assert_close(student.grad[0, [0, 1, 3]], expected_grad)
        self.assertEqual(student.grad[0, 2].item(), 0.0)

    def test_disjoint_teacher_mask_falls_back_to_raw_scores(self):
        legal = torch.tensor([[True, False, True], [True, True, False]])
        teacher = torch.tensor([[-torch.inf, 2., -torch.inf], [1., -torch.inf, 2.]])
        raw = torch.tensor([[0.1, 2., 0.3], [1., 0.7, 2.]])
        expected = torch.tensor([[0.1, -torch.inf, 0.3], [1., -torch.inf, -torch.inf]])
        torch.testing.assert_close(softkl.target_logits(teacher, raw, legal), expected)

    def test_selection_budgets_and_consensus(self):
        kl = np.linspace(0, 1, 1001)
        values = np.zeros((len(kl), 2))
        macro = kl > 0.8
        disagree = kl > 0.5
        arms, weights, anchors = softkl_training.select_indices(kl, values, macro, disagree, 10)
        self.assertEqual(len(set(arms[1])), 300)
        self.assertEqual(len(set(arms[2])), 300)
        self.assertTrue(60 <= anchors <= 75)
        self.assertFalse(disagree[arms[2][:anchors]].any())
        self.assertGreater(kl[arms[2]].mean(), kl[arms[1]].mean())
        np.testing.assert_array_equal(arms[3], np.arange(len(kl)))
        np.testing.assert_array_equal(arms[3], arms[4])
        self.assertTrue((weights > 0).all())
        self.assertGreater(weights[-1], weights[0])

    def test_weighted_kl_gradients(self):
        student = torch.zeros((2, 2), requires_grad=True)
        teacher = torch.tensor([[2., -1.], [-1., 3.]])
        rows = softkl.kl_rows(student, teacher, torch.ones_like(student, dtype=torch.bool))
        weights = torch.tensor([1., 3.])
        loss = softkl.soft_loss(rows, weights)
        torch.testing.assert_close(loss, (rows[0] + 3 * rows[1]) / 4)
        loss.backward()
        expected = (0.5 - teacher.softmax(1)) * weights[:, None] / weights.sum()
        torch.testing.assert_close(student.grad, expected)
