"""Tests for Direction A checkpoint, collection and resume contracts."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import torch
except ImportError:
    torch = None

if torch is not None:
    from counterspire.distill import parallel, runtime, sameobs, softkl, softkl_training
    from scripts.distill import run as prior
    from scripts.distill import run_sameobs


@unittest.skipIf(torch is None, "Direction A tests require numpy and torch")
class SameObservationTests(unittest.TestCase):
    def teacher_extra(self):
        return {"model_config": {"d_model": 384, "n_layers": 8, "n_heads": 8, "d_ff": 1536,
                                 "public_inputs_v2": True, "ironclad_control_v2": True},
                "tokenizer": {"known_draw_positions": True}, "vocab_hash": 17, "catalog_hash": 29,
                "actor_reset_flags": 23, "game_version": runtime.GAME_VERSION}

    def test_initializer_is_deterministic_and_preserves_extra(self):
        from dataclasses import make_dataclass

        teacher_extra = self.teacher_extra()
        teacher_config = make_dataclass("Config", [(key, type(value))
                                                  for key, value in teacher_extra["model_config"].items()])
        teacher = SimpleNamespace(config=teacher_config(**teacher_extra["model_config"]),
                                  parameters=lambda: (torch.zeros(1),))
        tokenizer = SimpleNamespace(layout="layout", vocab="vocab")

        class Network(torch.nn.Module):
            def __init__(self, layout, config, catalog):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.rand(config.d_model, 25186))

        modules = {
            "spire.evalpanel": {"load_catalog": lambda *args: None,
                               "load_policy_net": lambda *args, **kwargs: (teacher, tokenizer, 1, teacher_extra)},
            "spire.host": {"real_host_spec": lambda path: SimpleNamespace(vocab="vocab", catalog="catalog")},
            "spire.model": {"SpireNet": Network},
        }
        with (TemporaryDirectory() as tmp, patch.dict(sys.modules, self.modules(modules)),
              patch.dict("os.environ", {}), patch.object(runtime, "check_game")):
            path = Path(tmp) / "student.pt"
            settings = dict(game_dir=Path(tmp), teacher="teacher.pt", host_config="host.toml")
            rng = torch.random.get_rng_state()
            sameobs.initialize(path, settings, 2401, "teacher hash")
            first = torch.load(path, weights_only=True)
            sameobs.initialize(path, settings, 2401, "teacher hash")
            second = torch.load(path, weights_only=True)
            torch.testing.assert_close(torch.random.get_rng_state(), rng)
            self.assertEqual(first["format"], 1)
            self.assertEqual(first["counters"], {"version": 0, "updates": 0, "samples_seen": 0})
            self.assertEqual(first["report"]["student_parameters"], 160 * 25186)
            self.assertEqual(first["extra"], sameobs.student_extra(teacher_extra))
            self.assertEqual(teacher_extra["model_config"]["d_model"], 384)
            self.assertEqual(sameobs.STUDENT_WIDTHS, {"d_model": 160, "n_layers": 4, "n_heads": 8, "d_ff": 640})
            torch.testing.assert_close(first["ema"]["weight"], second["ema"]["weight"], rtol=0, atol=0)

    @staticmethod
    def modules(attributes):
        modules = {}
        for name, attrs in attributes.items():
            modules[name] = ModuleType(name)
            vars(modules[name]).update(attrs)
        return modules

    def test_same_observation_requires_matching_features_and_flags(self):
        teacher = self.teacher_extra()
        student = sameobs.student_extra(teacher)
        runtime.check_same_observation(student, teacher, 12, 12, sameobs.STUDENT_WIDTHS)
        with self.assertRaisesRegex(ValueError, "host flags"):
            runtime.check_same_observation(student, teacher, 12, 13, sameobs.STUDENT_WIDTHS)
        student["model_config"]["public_inputs_v2"] = False
        with self.assertRaisesRegex(ValueError, "model features"):
            runtime.check_same_observation(student, teacher, 12, 12, sameobs.STUDENT_WIDTHS)
        student = sameobs.student_extra(teacher)
        student["tokenizer"]["known_draw_positions"] = False
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            runtime.check_same_observation(student, teacher, 12, 12, sameobs.STUDENT_WIDTHS)

    def test_seed_panels_and_host_codec(self):
        sameobs.validate_seeds([40001], [41001], sameobs.PANEL)
        for teacher, dagger, evaluation in [
            ([20001], [41001], [92001, 92002]), ([40001], [20300], [92001, 92002]),
            ([40001], [40001], [92001, 92002]), ([40001], [41001], [41001, 92002]),
            ([40001, 40001], [41001], [92001, 92002]), ([runtime.GAME_SEED_LIMIT], [41001], [92001, 92002]),
        ]:
            with self.subTest(teacher=teacher, dagger=dagger, evaluation=evaluation), self.assertRaises(ValueError):
                sameobs.validate_seeds(teacher, dagger, evaluation)

    def test_collection_keeps_teacher_logits_on_shared_legal_support(self):
        class Session:
            frame = SimpleNamespace(n_actions=3, gvals=[10, 0, 0, 0, 0])

            def __init__(self):
                self.done = False

            def sample(self, policy):
                return object()

            def policy_outputs(self, policy):
                raw = policy.net.act_score_out(torch.tensor([policy.scores]))
                return {"logits": raw.masked_fill(torch.tensor([policy.mask]), -torch.inf),
                        "value": torch.tensor(policy.value)}

            def step(self, action):
                self.action = action
                self.done = True

            def outcome(self):
                return {"win": False, "floor": 10}

        def policy(scores, value):
            return SimpleNamespace(net=SimpleNamespace(act_score_out=torch.nn.Identity()), scores=scores,
                                   value=value, mask=[False, False, True])

        student, teacher = policy([2., 1., 9.], 0.), policy([1., 3., 8.], 1.)
        rt = SimpleNamespace(student=student, teacher=teacher)
        modules = {"spire.schema": {"G": SimpleNamespace(TOTAL_FLOOR=0, ACT_INDEX=1, KIND=2,
                                                        KIND_SUB=3, SEAT_SCREEN0=4),
                                    "Kind": SimpleNamespace(COMBAT=1, CARD_SELECT=2)},
                   "spire.tokenize": {"SampleBlock": SimpleNamespace(from_samples=lambda samples: None)}}
        with (TemporaryDirectory() as tmp, patch.dict(sys.modules, self.modules(modules)),
              patch.object(softkl, "pack_block", return_value={})):
            worker = Path(tmp) / "collect" / "worker-00"
            worker.mkdir(parents=True)
            for rollout, expected in (("teacher", 1), ("student", 0)):
                session = Session()
                rt.open = lambda seed: nullcontext(session)
                row = softkl.collect_one(rt, worker, 3, 91888, rollout_policy=rollout, same_observation=True)
                shard = Path(tmp) / row["shard"]
                data = softkl.load_shard(shard)
                self.assertEqual(session.action, expected)
                self.assertEqual(row["sha256"], runtime.sha256(shard))
                torch.testing.assert_close(data["teacher"].float(), torch.tensor([[1., 3., -torch.inf]]))
                self.assertEqual(data["legal"].tolist(), [[True, True, False]])
                self.assertTrue(data["meta"]["macro"].item())
                self.assertTrue(data["meta"]["is_disagree"].item())
                self.assertGreater(data["meta"]["kl_t_s"].item(), 0)
                self.assertEqual(data["meta"]["values"].tolist(), [[0., 1.]])
            teacher.mask = [False, True, False]
            session = Session()
            with self.assertRaisesRegex(ValueError, "legal support differs"):
                softkl.collect_one(rt, worker, 3, 91888, same_observation=True)

    def test_manifest_mismatch_and_corrupted_artifacts_are_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            sameobs.require_manifest(path, {"seed": 42}, False)
            sameobs.require_manifest(path, {"seed": 42}, True)
            with self.assertRaisesRegex(ValueError, "changed"):
                sameobs.require_manifest(path, {"seed": 43}, True)
            with self.assertRaises(FileExistsError):
                sameobs.require_manifest(path, {"seed": 42}, False)
            checkpoint = path.with_name("arm-0.pt")
            checkpoint.write_bytes(b"checkpoint")
            parallel.write_manifest(checkpoint.with_suffix(".json"),
                                    {"identity": "id", "checkpoint_sha256": runtime.sha256(checkpoint)})
            self.assertTrue(sameobs.completed_checkpoint(checkpoint, "id"))
            checkpoint.write_bytes(b"checkpoint with damage")
            with self.assertRaisesRegex(ValueError, "differs"):
                sameobs.completed_checkpoint(checkpoint, "id")

    def test_dagger_uses_exact_equal_budgets_and_consensus_anchors(self):
        kl = np.linspace(0, 3, 100)
        values = np.zeros((100, 2))
        macro = np.arange(100) % 2 == 0
        disagree = kl > np.median(kl)
        options, weights, anchors = softkl_training.select_indices(kl, values, macro, disagree, 42)
        self.assertEqual([len(options[arm]) for arm in (1, 2, 3, 4)], [30, 30, 100, 100])
        self.assertGreater(anchors, 0)
        self.assertTrue(np.all(~disagree[options[2][:anchors]]))
        self.assertEqual(len(np.unique(options[2])), 30)
        self.assertTrue(np.all(weights > 0))

    def test_epoch_resume_restores_optimizer_scheduler_and_ema(self):
        config = {**softkl_training.HYBRID_CONFIG, "same_observation": True, "epochs": 2,
                  "batch_size": 2, "warmup_steps": 2, "ema_decay": 0.8}

        class Net(torch.nn.Linear):
            def forward(self, inputs):
                return {"logits": super().forward(inputs)}

        class Runtime:
            student_extra = {"model_config": {}}

            def load_arm(self, path):
                net = Net(1, 2, bias=False)
                net.weight.data.zero_()
                return self.with_net(net)

            def with_net(self, net):
                return SimpleNamespace(net=net, device="cpu", tokenizer=None)

            def close(self):
                pass

        class Dataset:
            same_observation = True
            options = {arm: np.arange(4) for arm in (0, 1, 2, 3, 4)}
            weights = np.array([0.5, 0.9, 1.5, 2.5], dtype=np.float32)
            anchors = 1
            validation = np.arange(4)

            def __init__(self, *args, **kwargs):
                pass

            def batches(self, indices, tokenizer, rng):
                yield from np.array_split(rng.permutation(indices), 2)

            def batch(self, indices, policy):
                return (torch.tensor([[1.], [2.]]), torch.tensor([[1., 0.], [0., 2.]]),
                        torch.ones((2, 2), dtype=torch.bool))

        train_epoch = softkl_training._train_epoch
        with (TemporaryDirectory() as tmp, patch.object(prior, "load_runtime", return_value=Runtime()),
              patch.object(softkl_training, "Dataset", Dataset)):
            root = Path(tmp)
            for folder in ("uninterrupted", "resumed"):
                (root / folder / "trained").mkdir(parents=True)
            settings = {"student": "initial.pt"}
            arms = {0: [("source", "trajectory")]}

            def train(folder, resume):
                softkl_training._train_group(root / folder, settings, arms, "cpu", "identity",
                                             resume, False, config=config)

            train("uninterrupted", False)
            with patch.object(softkl_training, "_train_epoch") as call:
                def interrupt_after_epoch(*args, **kwargs):
                    if call.call_count == 3:
                        raise RuntimeError("interrupted")
                    return train_epoch(*args, **kwargs)

                call.side_effect = interrupt_after_epoch
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    train("resumed", False)
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                softkl_training._train_group(root / "resumed", settings, arms, "cpu", "changed",
                                             True, False, config=config)
            train("resumed", True)
            paths = [root / folder / "trained/arm-0.pt" for folder in ("uninterrupted", "resumed")]
            a, b = (torch.load(path, weights_only=True) for path in paths)
            torch.testing.assert_close(a["ema"]["weight"], b["ema"]["weight"], rtol=0, atol=0)
            self.assertEqual(b["counters"], {"version": 4, "updates": 4, "samples_seen": 8})
            self.assertEqual([x["train"] for x in a["report"]["history"]],
                             [x["train"] for x in b["report"]["history"]])

    def test_disk_preflight_reserves_both_pools(self):
        with TemporaryDirectory() as tmp, patch.object(softkl.shutil, "disk_usage") as usage:
            usage.return_value.free = 18 * softkl.GIB
            softkl.disk_preflight(Path(tmp), range(200), dagger_seeds=range(600))
            usage.return_value.free = 15 * softkl.GIB
            with self.assertRaisesRegex(RuntimeError, "disk budget"):
                softkl.disk_preflight(Path(tmp), range(200), dagger_seeds=range(600))

    def write_pool(self, directory, seed, protocol, rollout):
        directory.mkdir()
        key = str(seed)
        path = directory / "seed.pt"
        path.write_bytes(key.encode())
        row = {"key": key, "seed": key, "shard": path.name,
               "bytes": path.stat().st_size, "sha256": runtime.sha256(path)}
        parallel.write_manifest(directory / "collect.jsonl", row)
        parallel.write_manifest(directory / "collect.manifest.json",
                                {"version": 1, "keys": [key],
                                 "protocol": {**protocol, "rollout_policy": rollout,
                                              "actor_student_sha256": f"actor-{seed}"}})
        return row

    def test_replay_train_preserves_pool_order_and_resume_identity(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            protocol = {"same_observation": True, "checkpoints": {"teacher": "original"}}
            dirs = [out / name for name in ("teacher", "round-1", "dagger")]
            rows = [self.write_pool(path, 40001 + i, protocol, rollout)
                    for i, (path, rollout) in enumerate(zip(dirs, ("teacher", "student", "student")))]
            replay = sameobs.read_replay_pools(dirs[:2], protocol, [40003, 20001, 20002])
            checkpoint = out / "base.pt"
            checkpoint.write_bytes(b"base")
            args = out, {"student": checkpoint}, dirs[2], (1, 2, 3, 4), {}, ["cpu"]
            with patch.object(softkl_training, "_train_group") as group:
                sameobs.train(*args, False, replay_pools=replay)
                self.assertEqual(group.call_args.args[2], dict.fromkeys(range(1, 5), list(zip(dirs, rows))))
                identity = group.call_args.kwargs["identity"]
                sameobs.train(*args, True, replay_pools=replay)
                self.assertEqual(group.call_args.kwargs["identity"], identity)
                with self.assertRaisesRegex(ValueError, "changed"):
                    sameobs.train(*args, True, replay_pools=dict(reversed(list(replay.items()))))
            manifest = json.loads((out / "trained/dagger.json").read_text())
            self.assertEqual(manifest["base_sha256"], runtime.sha256(checkpoint))
            self.assertEqual(manifest["collections"], [
                {"directory": str(directory), "manifest_sha256": runtime.sha256(directory / "collect.manifest.json"),
                 "shards": [row["sha256"]]} for directory, row in zip(dirs, rows)])

    def test_replay_rejects_incompatible_incomplete_overlapping_and_corrupt_pools(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol = {"same_observation": True, "checkpoints": {"teacher": "original"}}
            pool, duplicate, reserved, foreign = (root / name for name in ("pool", "dupe", "reserved", "foreign"))
            self.write_pool(pool, 42001, protocol, "teacher")
            self.write_pool(duplicate, 42001, protocol, "student")
            self.write_pool(reserved, 20001, protocol, "teacher")
            self.write_pool(foreign, 42003, {**protocol, "checkpoints": {"teacher": "different"}}, "student")
            for paths, excluded in [([pool, duplicate], []), ([pool], [42001, 43001, 43002]),
                                    ([pool], [43001, 42001, 42002]), ([reserved], [])]:
                with self.subTest(paths=paths, excluded=excluded), self.assertRaisesRegex(ValueError, "overlapping"):
                    sameobs.read_replay_pools(paths, protocol, excluded)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                sameobs.read_replay_pools([foreign], protocol, [])
            (pool / "seed.pt").write_bytes(b"xxxxx")
            with self.assertRaisesRegex(ValueError, "invalid committed shard"):
                sameobs.read_replay_pools([pool], protocol, [])
            (pool / "collect.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "incomplete replay pool"):
                sameobs.read_replay_pools([pool], protocol, [])

    def test_base_cli_skips_teacher_and_reserves_only_new_shards(self):
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            out = workspace / "output"
            checkpoint = workspace / "base.pt"
            checkpoint.write_bytes(b"base")
            teacher = workspace / "runs/ironclad-main-v1/ironclad" / prior.WEIGHTS["IRONCLAD"][1]
            teacher.parent.mkdir(parents=True)
            teacher.write_bytes(b"teacher")
            (teacher.parent.parent / "removal-ratings.json").write_text("{}")
            host = workspace / "spirenet-v01150/py/configs/hosts/linux.toml"
            host.parent.mkdir(parents=True)
            host.write_text("")
            args = ["run_sameobs", "--workspace", tmp, "--out", str(out), "--base-checkpoint", str(checkpoint),
                    "--replay-pool", str(workspace / "teacher"), "--replay-pool", str(workspace / "round-1"),
                    "--dagger-seeds", "42001", "--eval-seeds", "20001", "20002"]
            with (patch.object(sameobs, "validate_base_checkpoint") as validate,
                  patch.object(sameobs, "initialize") as initialize,
                  patch.object(sameobs, "read_replay_pools", return_value={}) as replay,
                  patch.object(run_sameobs, "collect") as collect,
                  patch.object(sameobs, "train", return_value={4: out / "arm-4.pt"}) as train,
                  patch.object(run_sameobs.run_softkl, "evaluate") as evaluate,
                  patch.object(softkl.shutil, "disk_usage", return_value=SimpleNamespace(free=16 * softkl.GIB)),
                  patch.object(softkl, "disk_preflight", wraps=softkl.disk_preflight) as preflight,
                  patch.object(sys, "path", sys.path.copy())):
                with patch.object(sys, "argv", args):
                    run_sameobs.main()
                initialize.assert_not_called()
                self.assertEqual(preflight.call_count, 2)
                self.assertEqual(preflight.call_args.args, (out, []))
                self.assertEqual(preflight.call_args.kwargs, {"dagger_seeds": [42001]})
                self.assertEqual(validate.call_args.args[0]["student"], checkpoint)
                self.assertEqual(replay.call_args.args[0], [workspace / "teacher", workspace / "round-1"])
                self.assertEqual(replay.call_args.args[2], [42001, 20001, 20002])
                collect.assert_called_once()
                self.assertEqual(collect.call_args.args[1]["student"], checkpoint)
                self.assertEqual(collect.call_args.args[4], "student")
                train.assert_called_once()
                self.assertEqual(train.call_args.args[1]["student"], checkpoint)
                self.assertEqual(train.call_args.args[3], (1, 2, 3, 4))
                self.assertEqual(evaluate.call_args.args[3][0], checkpoint)
                manifest = json.loads((out / "run.manifest.json").read_text())
                self.assertEqual(manifest["base_checkpoint"],
                                 {"path": str(checkpoint), "sha256": runtime.sha256(checkpoint)})
                checkpoint.write_bytes(b"changed base")
                with patch.object(sys, "argv", [*args, "--resume"]), self.assertRaisesRegex(ValueError, "changed"):
                    run_sameobs.main()

    def test_validate_base_rejects_wrong_format_or_model(self):
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "base.pt"
            settings = {"student": checkpoint}
            torch.save({"format": 2}, checkpoint)
            with self.assertRaisesRegex(ValueError, "format-1"):
                sameobs.validate_base_checkpoint(settings, Path(tmp))
            torch.save({"format": 1}, checkpoint)
            rt = SimpleNamespace(student_extra=self.teacher_extra(), close=lambda: None)
            with patch.object(prior, "load_runtime", return_value=rt), self.assertRaisesRegex(ValueError, "4M"):
                sameobs.validate_base_checkpoint(settings, Path(tmp))

    def test_cli_rejects_reserved_seeds_before_creating_output(self):
        with TemporaryDirectory() as tmp, patch("sys.stderr"):
            out = Path(tmp) / "new"
            with patch("sys.argv", ["run_sameobs", "--workspace", tmp, "--out", str(out),
                                    "--teacher-seeds", "20001", "--eval-seeds", "92001", "92002"]):
                with self.assertRaises(SystemExit) as exc:
                    run_sameobs.main()
            self.assertEqual(exc.exception.code, 2)
            self.assertFalse(out.exists())
