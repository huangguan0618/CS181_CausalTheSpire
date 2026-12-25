from contextlib import contextmanager
from dataclasses import replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from counterspire.distill import parallel, runtime, stages, training
from scripts.distill import run as cli


class Game:
    def __init__(self, fixture, seed):
        self.fixture, self.seed = fixture, seed
        self.actions = []

    @property
    def done(self):
        return len(self.actions) == 2

    def fingerprint(self):
        return f"{self.seed}:{self.actions}:{self.fixture.drift}"

    def logits(self, policy):
        return [0, 3, None] if policy is self.fixture.teacher else [4, -4, None]

    def sample(self, policy):
        return [1.0, 0.0]

    def step(self, action):
        assert action in (0, 1)
        self.actions.append(action)

    def outcome(self):
        return {"win": bool(self.actions[0]), "floor": 20 + self.actions[0]}


class LongGame(Game):
    @property
    def done(self):
        return len(self.actions) == 13

    @property
    def position(self):
        return {"floor": len(self.actions) + 1, "act_index": len(self.actions) // 5}


class Fixture:
    ascension = 10
    provenance = {"game": "fixture"}
    drift = False

    def __init__(self, character="IRONCLAD"):
        self.character = character
        self.student, self.teacher = object(), object()

    @contextmanager
    def open(self, seed):
        yield Game(self, seed)

    def with_net(self, net):
        return replace(self.student, net=net)


class LongFixture(Fixture):
    @contextmanager
    def open(self, seed):
        yield LongGame(self, seed)


def fixture_worker(settings, device, log_dir):
    from functools import partial

    mode, options = settings
    fixture = Fixture()
    if mode == "collect":
        return partial(cli.collect_one, fixture, options)
    if mode == "screen":
        return partial(cli.screen_one, fixture, options)
    policies = {0: fixture.student, 1: fixture.teacher, 2: fixture.student, 3: fixture.teacher}
    return partial(cli.eval_one, fixture, options, policies)


class StageTests(unittest.TestCase):
    def collect(self, fixture):
        return stages.collect(fixture, [11, 12], max_nodes_per_seed=1, max_decisions=2)

    def screen(self, fixture, nodes):
        return stages.screen(fixture, nodes, pairs=3, seed=7, bootstrap_samples=25,
                             max_decisions=2, min_ci=0)

    def test_collect_and_replay_both_characters(self):
        for role in stages.CHARACTERS:
            fixture = Fixture(role)
            nodes, runs = self.collect(fixture)
            self.assertEqual(len(nodes), 2)
            self.assertEqual([row["win"] for row in runs], [False, False])
            for node in nodes:
                self.assertEqual((node["character"], node["student_action"], node["teacher_action"]), (role, 0, 1))
                self.assertGreater(node["teacher_confidence"], 0.9)
                self.assertIsNone(node["teacher_logits"][2])
                with stages.replay(fixture, node) as game:
                    self.assertEqual(game.fingerprint(), node["replay_hashes"][-1])

    def test_seeded_disagreement_sampling(self):
        def sample(seeds, sample_seed):
            nodes, _ = stages.collect(LongFixture(), seeds, max_nodes_per_seed=8,
                                      max_decisions=13, sample_seed=sample_seed)
            return {seed: [n["step"] for n in nodes if n["seed"] == seed] for seed in seeds}
        rows = sample([11, 12], 2401)
        self.assertEqual(rows, sample([12, 11], 2401))
        self.assertNotEqual(rows, sample([11, 12], 2402))
        for steps in rows.values():
            self.assertEqual(len(set(steps)), 8)
            self.assertEqual(steps, sorted(steps))
            self.assertTrue(set(steps) <= set(range(13)))

    def test_collect_samples_disagreements_across_the_full_game(self):
        fixture = LongFixture()
        nodes, runs = stages.collect(fixture, [11], max_nodes_per_seed=4, max_decisions=13)
        self.assertEqual([n["step"] for n in nodes], [0, 4, 8, 12])
        self.assertEqual([n["floor"] for n in nodes], [1, 5, 9, 13])
        self.assertEqual({n["act_index"] for n in nodes}, {0, 1, 2})
        self.assertEqual(runs[0]["trainable_disagreements"], 13)
        for node in nodes:
            self.assertEqual(len(node["prefix"]), node["step"])
            with stages.replay(fixture, node):
                pass
        midpoint, _ = stages.collect(fixture, [11], max_nodes_per_seed=1, max_decisions=13)
        self.assertEqual(midpoint[0]["step"], 6)

    def test_losing_only_collect_skips_teacher_for_wins(self):
        teacher_seeds = []
        resets = []

        class MixedGame(LongGame):
            def logits(self, policy):
                if policy is self.fixture.teacher:
                    teacher_seeds.append(self.seed)
                return super().logits(policy)

            def outcome(self):
                return {"win": self.seed == 11, "floor": 20 + (self.seed == 11)}

        class MixedFixture(Fixture):
            @contextmanager
            def open(self, seed):
                resets.append(seed)
                yield MixedGame(self, seed)

        nodes, runs = stages.collect(MixedFixture(), [11, 12], max_nodes_per_seed=4,
                                     max_decisions=13, only_losing_runs=True)
        self.assertEqual(resets, [11, 12, 12])
        self.assertEqual(teacher_seeds, [12] * 13)
        self.assertEqual([(row["win"], row["decisions"]) for row in runs], [(True, 13), (False, 13)])
        self.assertEqual([row["step"] for row in nodes], [0, 4, 8, 12])
        self.assertEqual({(row["seed"], row["student_win"], row["student_floor"]) for row in nodes},
                         {(12, False, 20)})

    def test_greedy_reuse_and_default_hash_audit(self):
        fixture = Fixture()
        options = dict(pairs=1, seed=9, bootstrap_samples=5, max_decisions=2, temperature=0)
        nodes, _ = stages.collect(fixture, range(100), max_nodes_per_seed=1, max_decisions=2)
        expected = stages.screen(fixture, nodes, **options)
        audited = {node["id"] for node in nodes
                   if int(hashlib.sha256(node["id"].encode()).hexdigest(), 16) < 0.05 * 2**256}
        self.assertGreater(len(audited), 0)
        self.assertLess(len(audited), len(nodes))
        with patch.object(stages, "replay", wraps=stages.replay) as replay_calls:
            self.assertEqual(stages.screen(fixture, nodes, **options, reuse_student_outcome=True), expected)
            self.assertEqual(replay_calls.call_count, len(nodes) + len(audited))
        bad = next(node for node in nodes if node["id"] in audited)
        for wrong in (dict(bad, student_floor=21), dict(bad, student_win=True)):
            with self.assertRaisesRegex(RuntimeError, "student outcome mismatch"):
                stages.screen(fixture, [wrong], **options, reuse_student_outcome=True)
        old_node = {k: v for k, v in nodes[0].items() if k not in ("student_floor", "student_win")}
        with patch.object(stages, "replay", wraps=stages.replay) as replay_calls:
            self.assertEqual(stages.screen(fixture, [old_node], **options, reuse_student_outcome=True),
                             expected[:1])
            self.assertEqual(replay_calls.call_count, 2)
        self.assertEqual(stages.screen(fixture, [dict(bad, student_win=True)], **options,
                                       only_losing_runs=True), [])
        with self.assertRaisesRegex(ValueError, "reuse requires"):
            stages.screen(fixture, nodes, **dict(options, pairs=2, temperature=1), reuse_student_outcome=True)

    def test_floor_ablation_adds_only_zero_win_gain_at_threshold(self):
        nodes, _ = self.collect(Fixture())
        scored = [{"id": node["id"], "win_gain": gain, "win_gain_ci": [gain, gain], "floor_gain": floor}
                  for node, gain, floor in zip(nodes, [0, -1], [4, 10])]
        for threshold in (None, 5):
            with self.assertRaisesRegex(ValueError, "0 causal"):
                stages.select(nodes, scored, 1, 0, min_gain=0, min_floor_gain=threshold)
        selected = stages.select(nodes, scored, 1, 0, min_gain=0, min_floor_gain=4)
        self.assertEqual(selected[3], nodes[:1])

    def test_greedy_single_pair_matches_greedy_evaluation(self):
        fixture = Fixture()
        nodes, _ = self.collect(fixture)
        options = dict(pairs=1, seed=9, bootstrap_samples=5, max_decisions=2, temperature=0)
        row, = stages.screen(fixture, [nodes[0]], **options)
        baseline = stages.evaluate_policy(fixture, 11, fixture.student, 2)
        self.assertEqual(row["pairs"][0]["student"], baseline)
        self.assertEqual((row["student_win"], row["teacher_win"], row["win_gain"], row["floor_gain"]),
                         (False, True, 1, 1))
        self.assertEqual(row["win_gain_ci"], [1, 1])
        self.assertTrue(row["eligible"])
        self.assertFalse(stages.screen(fixture, nodes, **options, min_gain=1)[0]["eligible"])
        reversed_node = {**nodes[0], "student_action": 1, "teacher_action": 0}
        self.assertEqual(stages.screen(fixture, [reversed_node], **options)[0]["win_gain"], -1)
        with self.assertRaisesRegex(ValueError, "one greedy pair"):
            stages.screen(fixture, nodes, **{**options, "temperature": 1})

    def test_replay_validates_a_nonempty_prefix(self):
        fixture = Fixture()
        nodes, _ = stages.collect(fixture, [11], max_nodes_per_seed=2, max_decisions=2)
        self.assertEqual(nodes[1]["prefix"], [0])
        with stages.replay(fixture, nodes[1]) as game:
            self.assertEqual(game.actions, [0])
        fixture.drift = True
        with self.assertRaisesRegex(RuntimeError, "replay drift"):
            with stages.replay(fixture, nodes[1]):
                self.fail("accepted a drifted frame")

    def test_screen_direction_reproducibility_and_terminal_cap(self):
        fixture = Fixture()
        nodes, _ = self.collect(fixture)
        scored = self.screen(fixture, nodes)
        self.assertEqual(scored, self.screen(fixture, nodes))
        for row in scored:
            self.assertEqual((row["win_gain"], row["win_gain_ci"], row["eligible"]), (1, [1, 1], True))
            self.assertEqual(len({pair["policy_seed"] for pair in row["pairs"]}), 3)
        with self.assertRaisesRegex(RuntimeError, "decision limit"):
            stages.screen(fixture, nodes, pairs=2, seed=7, bootstrap_samples=5, max_decisions=1)

    def test_selection_limits_and_rankings(self):
        fixture = Fixture()
        nodes, _ = self.collect(fixture)
        scored = self.screen(fixture, nodes)
        nodes[0]["teacher_confidence"], nodes[1]["teacher_confidence"] = 0.9, 0.5
        scored[0]["win_gain"], scored[1]["win_gain"] = 0.5, 0.8
        selected = stages.select(nodes, scored, 1, 3)
        self.assertTrue(all(len(rows) == 1 for rows in selected.values()))
        self.assertEqual(selected[2], [nodes[0]])
        self.assertEqual(selected[3], [nodes[1]])
        self.assertEqual(selected, stages.select(nodes, scored, 1, 3))
        with self.assertRaisesRegex(ValueError, "qualified"):
            stages.select(nodes, scored, 3, 3)

    def test_independent_evaluation_matches_counterspire(self):
        fixture = Fixture()
        policies = {0: fixture.student, 1: fixture.teacher, 2: fixture.student, 3: fixture.teacher}
        with self.assertRaisesRegex(ValueError, "overlap"):
            stages.evaluate(fixture, [21, 22], policies, max_decisions=2, excluded_seeds=[21])
        runs = stages.evaluate(fixture, [21, 22], policies, max_decisions=2, excluded_seeds=[11, 12])
        with TemporaryDirectory() as tmp:
            paths = {arm: Path(tmp) / str(arm) for arm in runs}
            for arm, rows in runs.items():
                paths[arm].write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            summary = stages.summarize(paths, bootstrap_samples=20)
        self.assertEqual(summary["baseline"]["pairs"], 2)
        self.assertEqual(summary["baseline"]["win_rate_difference"], 0)
        self.assertEqual(summary["causal_sft"]["win_rate_difference"], 1)
        self.assertEqual(summary["causal_sft"]["mean_floor_difference"], 1)

    def test_game_version_preflight(self):
        with TemporaryDirectory() as tmp:
            game = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError, "sts2.dll"):
                runtime.check_game(game)
            for version in ("v0.114.0", "v0.115.0"):
                (game / "release_info.json").write_text(json.dumps({"version": version}))
                (game / "fair-localization-eng.json").touch()
                (game / "sts2.dll").touch()
                with self.assertRaisesRegex(ValueError, r"pinned v0\.115\.0"):
                    runtime.check_game(game)
            with patch.object(runtime, "GAME_SHA256", runtime.sha256(game / "sts2.dll")):
                with self.assertRaisesRegex(ValueError, "localization bundle hash"):
                    runtime.check_game(game)
                with patch.object(runtime, "BUNDLE_SHA256", runtime.sha256(game / "fair-localization-eng.json")):
                    runtime.check_game(game)

    def test_smoke_measures_disagreements_on_both_roles(self):
        for role in stages.CHARACTERS:
            run, = stages.smoke(Fixture(role), [11], max_decisions=2)
            self.assertEqual((run["decisions"], run["disagreements"], run["trainable_disagreements"]), (2, 2, 2))
            self.assertGreater(run["seconds"], 0)

    def test_training_orchestration_exact_equal_budget_and_kl(self):
        fixture = Fixture()
        fixture.student = runtime.Policy("original", None, None, "cpu")
        nodes, _ = self.collect(fixture)
        scored = self.screen(fixture, nodes)
        calls = []

        def fit(policy, examples, config, kl):
            calls.append((policy, len(examples), kl))
            return "updated", {"updates": 1}

        with patch.object(training, "_fit", side_effect=fit):
            policies, reports = training.train_arms(fixture, nodes, scored, training.TrainConfig(1))
        self.assertIs(policies[0], fixture.student)
        self.assertEqual(calls, [(fixture.student, 1, 0), (fixture.student, 1, 0), (fixture.student, 1, 0.1)])
        self.assertEqual([len(reports[arm]["node_ids"]) for arm in range(4)], [0, 1, 1, 1])


class ParallelTests(unittest.TestCase):
    def test_prepare_training_copies_exact_pool_checkpoints(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pool, out = root / "audit", root / "combined"
            (pool / "ironclad").mkdir(parents=True)
            out.mkdir()
            names = [Path("removal-ratings.json"), *(Path("ironclad") / name for name in (
                *cli.WEIGHTS["IRONCLAD"], "student-migration.json", "teacher-migration.json"))]
            for name in names:
                (pool / name).write_bytes(str(name).encode())
            args = SimpleNamespace(out=out, checkpoint_run=None, pool=[str(pool)], game_dir=root)
            with patch.object(runtime, "check_game"), patch.object(runtime, "migrate_checkpoint") as migrate:
                cli.prepare(args, root, ["IRONCLAD"])
                cli.prepare(args, root, ["IRONCLAD"])
                migrate.assert_not_called()
                for name in names:
                    self.assertEqual((out / name).read_bytes(), (pool / name).read_bytes())
                conflicting = out / "ironclad" / cli.WEIGHTS["IRONCLAD"][0]
                conflicting.write_bytes(b"existing")
                with self.assertRaisesRegex(ValueError, "matching assets"):
                    cli.prepare(args, root, ["IRONCLAD"])
                self.assertEqual(conflicting.read_bytes(), b"existing")

    def test_training_merges_journals_and_injects_legacy_student_outcomes(self):
        fixture = Fixture()
        options = dict(pairs=1, seed=9, bootstrap_samples=5, max_decisions=2, temperature=0)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pools = [root / name for name in ("audit", "expansion")]
            expected = []
            for seed, pool in enumerate(pools, 11):
                out = pool / "ironclad"
                out.mkdir(parents=True)
                nodes, runs = stages.collect(fixture, [seed], max_nodes_per_seed=1, max_decisions=2)
                expected.extend(nodes)
                scores = stages.screen(fixture, nodes, **options)
                for stage, key, row in (
                    ("collect", str(seed), {"run": runs[0], "nodes": [
                        {k: v for k, v in nodes[0].items() if k not in ("student_win", "student_floor")}]}),
                    ("screen", nodes[0]["id"], scores[0]),
                ):
                    cli.write_json(out / f"{stage}.manifest.json", {"keys": [key]})
                    cli.write_runs(out / f"{stage}.jsonl", [dict(row, key=key)])
            nodes, scores, seeds = cli.training_pool(root / "ironclad", [*pools, pools[0]])
            self.assertEqual(nodes, expected)
            self.assertEqual([row["win_gain"] for row in scores], [1, 1])
            self.assertEqual(seeds, {11, 12})
    def test_resume_and_worker_count_independence(self):
        fixture = Fixture()
        nodes, _ = stages.collect(fixture, [11, 12, 13], max_nodes_per_seed=1, max_decisions=2)
        seed_tasks = {str(seed): seed for seed in (11, 12, 13)}
        cases = {
            "collect": (seed_tasks, dict(max_nodes_per_seed=1, max_decisions=2)),
            "screen": ({node["id"]: node for node in nodes},
                       dict(pairs=1, seed=7, bootstrap_samples=5, max_decisions=2, temperature=0)),
            "eval": (seed_tasks, dict(max_decisions=2)),
        }
        for name, (tasks, options) in cases.items():
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                serial, concurrent = Path(tmp) / "serial", Path(tmp) / "parallel"
                serial.mkdir()
                concurrent.mkdir()
                kwargs = dict(tasks=tasks, protocol=options, devices=["cpu"], factory=fixture_worker,
                              settings=(name, options))
                parallel.run_stage(serial, name, **kwargs, resume=False, workers=1)
                parallel.run_stage(concurrent, name, **kwargs, resume=False, workers=2)
                expected = parallel.read_stage(serial, name)
                self.assertEqual(parallel.read_stage(concurrent, name), expected)
                journal = concurrent / f"{name}.jsonl"
                committed = journal.read_bytes().splitlines(keepends=True)[0]
                journal.write_bytes(committed + b'{"partial":')
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    parallel.read_stage(concurrent, name)
                with self.assertRaisesRegex(FileExistsError, "--resume"):
                    parallel.run_stage(concurrent, name, **kwargs, resume=False, workers=2)
                with self.assertRaisesRegex(ValueError, "changed"):
                    parallel.run_stage(concurrent, name, **{**kwargs, "protocol": {}}, resume=True, workers=2)
                parallel.run_stage(concurrent, name, **kwargs, resume=True, workers=2)
                self.assertTrue(journal.read_bytes().startswith(committed))
                self.assertEqual(parallel.read_stage(concurrent, name), expected)

    def test_cli_accepts_resume_and_worker_devices(self):
        with TemporaryDirectory() as tmp, patch.object(cli, "run") as run:
            args = ["run.py", "collect", "--workspace", tmp, "--out", tmp,
                    "--resume", "--workers", "2", "--devices", "cuda:0,cuda:1"]
            with patch.object(sys, "argv", args), patch.dict(os.environ):
                cli.main()
            parsed, _ = run.call_args.args
            self.assertTrue(parsed.resume)
            self.assertEqual((parsed.workers, parsed.devices), (2, ["cuda:0", "cuda:1"]))

    def test_tagged_eval_excludes_all_training_pools_and_uses_own_journal(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            trained = root / "ironclad" / "trained-floor4"
            trained.mkdir(parents=True)
            for arm in (1, 2, 3):
                (trained / f"arm-{arm}.pt").touch()
            cli.write_json(trained / "training-inputs.json", {"seeds": [11, 12]})
            args = ["run.py", "eval", "--workspace", tmp, "--out", tmp, "--character", "IRONCLAD",
                    "--train-tag", "floor4", "--eval-seeds"]
            with patch.object(cli, "stage") as stage, patch.object(cli, "evaluation_paths"), patch.dict(os.environ):
                with patch.object(sys, "argv", [*args, "12", "21"]):
                    with self.assertRaisesRegex(ValueError, "overlap"):
                        cli.main()
                stage.assert_not_called()
                with patch.object(sys, "argv", [*args, "21", "22"]):
                    cli.main()
            self.assertEqual(stage.call_args.args[1], root / "ironclad" / "eval-floor4")
            self.assertEqual(stage.call_args.kwargs["arm_paths"][3], trained / "arm-3.pt")


@unittest.skipUnless(importlib.util.find_spec("spire"), "requires the upstream SpireNet checkout")
class RuntimeAlignmentTests(unittest.TestCase):
    def test_shrink_amount_restores_legacy_frame_in_both_directions(self):
        from spire.proto import parse_frame
        from spire.schema import G, Kind, PowerCol, Table
        from spire.synth import FrameBuilder
        from spire.vocab import Vocab, make_synthetic_vocab

        definition = make_synthetic_vocab()
        definition["categories"]["power"]["entries"].append("SHRINK_POWER")
        definition["categories"]["var_name"]["entries"].extend(["DamageDecrease", "Amount"])
        vocab = Vocab(definition)
        shrink = vocab.id("power", "SHRINK_POWER")
        decrease = vocab.id("var_name", "DamageDecrease")
        amount = vocab.id("var_name", "Amount")

        def make_frame(printed, *, finite=False, floor=9, damage=30):
            builder = FrameBuilder()
            builder.step_id = 62
            builder.glob[G.KIND] = Kind.CARD_SELECT if finite else Kind.COMBAT
            builder.glob[G.IN_COMBAT], builder.glob[G.TOTAL_FLOOR] = 1, floor
            stack = vocab.id("enum:PowerStackType", "Counter" if finite else "Single")
            for value in (1, 2):
                icon = value if finite else 0
                creature = builder.add(Table.CREATURES)
                powers = builder.new_rows(Table.POWERS, 1)
                powers[0, [PowerCol.POWER_ID, PowerCol.STACK_TYPE, PowerCol.AMOUNT]] = [shrink, stack, icon]
                power = builder.attach(Table.POWERS, creature, powers).start
                rows = [[Table.POWERS, power, -1, decrease, damage, damage, damage, 0]]
                if printed:
                    value = icon if finite else -1
                    rows.append([Table.POWERS, power, -1, amount, value, value, value, 0])
                builder.attach_vars(Table.POWERS, power, rows)
                relic = builder.add(Table.RELICS)
                builder.attach_vars(Table.RELICS, relic, [[Table.RELICS, relic, -1, amount, 5, 5, 5, 0]])
            return parse_frame(builder.build(), verify_hashes=True)

        for finite in (False, True):
            for legacy_printed in (False, True):
                with self.subTest(finite=finite, legacy_printed=legacy_printed):
                    recorded = make_frame(legacy_printed, finite=finite)
                    fresh = make_frame(not legacy_printed, finite=finite)
                    digest = runtime._frame_fingerprint(recorded.payload)
                    repaired = runtime._restore_shrink_amount(fresh, digest, vocab)
                    self.assertIsNotNone(repaired)
                    self.assertEqual(repaired.payload, recorded.payload)
                    session = runtime.Session(None, fresh, SimpleNamespace(tokenizer=SimpleNamespace(
                        config=SimpleNamespace(public_history=False, cycle_ban=False), vocab=vocab)))
                    self.assertTrue(session.restore_replay_frame(digest))
                    self.assertEqual(session.fingerprint(), digest)
                    for changed in (make_frame(not legacy_printed, finite=finite, floor=10),
                                    make_frame(not legacy_printed, finite=finite, damage=31)):
                        self.assertIsNone(runtime._restore_shrink_amount(changed, digest, vocab))

    def test_trial_replay_restores_only_the_collected_entrant_number(self):
        from spire.proto import parse_frame
        from spire.schema import G, Kind, OptionKind, Table, VarFlag, Verb
        from spire.synth import FrameBuilder
        from spire.vocab import Vocab, make_synthetic_vocab

        definition = make_synthetic_vocab()
        definition["categories"]["event"]["entries"].append("TRIAL")
        definition["categories"]["var_name"]["entries"].append("EntrantNumber")
        vocab = Vocab(definition)
        event = vocab.id("event", "TRIAL")
        entrant = vocab.id("var_name", "EntrantNumber")

        def make_frame(number, *, floor=37, event_id=event, flag=VarFlag.LOCSTRING):
            builder = FrameBuilder()
            builder.step_id = 481
            builder.glob[G.KIND], builder.glob[G.EVENT_ID], builder.glob[G.TOTAL_FLOOR] = Kind.EVENT, event_id, floor
            for position in range(2):
                option = builder.add(Table.OPTIONS, kind=OptionKind.EVENT_OPTION, pos=position)
                builder.attach_vars(Table.OPTIONS, option, [[Table.OPTIONS, option, -1,
                                                             entrant, number, number, number, flag]])
                builder.add(Table.ACTIONS, verb=Verb.CHOOSE_OPTION, src_table=Table.OPTIONS, src_row=option)
            return parse_frame(builder.build(), verify_hashes=True)

        recorded, fresh = make_frame(155), make_frame(885)
        digest = runtime._frame_fingerprint(recorded.payload)
        self.assertNotEqual(digest, runtime._frame_fingerprint(fresh.payload))
        repaired = runtime._restore_trial_entrant(fresh, digest, vocab)
        self.assertEqual(repaired.payload, recorded.payload)
        for invalid in (make_frame(885, floor=38), make_frame(885, event_id=2),
                        make_frame(885, flag=0), make_frame(100)):
            self.assertIsNone(runtime._restore_trial_entrant(invalid, digest, vocab))

    def test_student_reward_rules_apply_to_both_hosts_with_distinct_observations(self):
        from spire.schema import ResetFlag

        spec = SimpleNamespace(command=["host"], env={"SPIREHOST_DISABLE_BOWLER_HAT_ORDER_FIX": "0"},
                               vocab=None, catalog=None, missing=lambda: [])
        cfg = SimpleNamespace(forecast=True, calc=True, route_summary=True, known_draw_positions=False,
                              structured_obs=False, public_inputs_v2=False, removal_rule=False,
                              public_history=False, cycle_ban=False)
        student = SimpleNamespace(config=cfg, vocab=None)
        teacher = SimpleNamespace(config=SimpleNamespace(**(vars(cfg) | {"public_inputs_v2": True})), vocab=None)
        flags_seen = []
        extra = {"vocab_hash": 1, "catalog_hash": 2}

        def make_host(config):
            def reset(seed, characters, ascension, *, flags):
                self.assertEqual(config.env["SPIREHOST_DISABLE_BOWLER_HAT_ORDER_FIX"], "1")
                self.assertEqual(seed, 10009)
                flags_seen.append(flags)
                return None

            return SimpleNamespace(reset=reset, close=lambda: None)

        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ),
            patch.object(runtime, "check_game"),
            patch.object(runtime, "sha256", return_value="hash"),
            patch.object(runtime.subprocess, "check_output", return_value=runtime.SPIRENET_COMMIT),
            patch("spire.actor.parse_lineup", return_value=[5]),
            patch("spire.host.real_host_spec", return_value=spec),
            patch("spire.host.HostProcess", side_effect=make_host),
            patch("spire.evalpanel.load_policy_net",
                  side_effect=[(None, student, None, extra), (None, teacher, None, extra)]),
        ):
            rt = runtime.SpireRuntime(directory, None, directory, "IRONCLAD", 10,
                                      None, None, "cpu", directory, None)
            with rt.open(10009) as session:
                peer = session._start_teacher()
                self.assertEqual((session.seed, peer.seed), (10009, 10009))
            rt.close()
        self.assertEqual(flags_seen[0] ^ flags_seen[1], ResetFlag.PUBLIC_INPUTS_V2)
        self.assertTrue(flags_seen[1] & ResetFlag.PUBLIC_INPUTS_V2)

    def test_runtime_reuses_hosts_resets_per_session_and_replaces_dead_hosts(self):
        class Host:
            def __init__(self, config):
                self.config, self.seeds, self.closed, self.alive = config, [], 0, True

            def reset(self, seed, characters, ascension, *, flags):
                self.seeds.append((seed, flags))
                return object()

            def close(self):
                self.closed += 1
                self.alive = False

        rt = runtime.SpireRuntime.__new__(runtime.SpireRuntime)
        from spire.host import HostConfig

        rt.host_config = HostConfig(log_path="/tmp/student.log")
        rt._hosts, rt._session_open = {}, False
        rt.flags = rt.teacher_flags = 4
        rt.characters, rt.ascension = [2], 10
        rt.student = rt.teacher = SimpleNamespace(tokenizer=SimpleNamespace(
            config=SimpleNamespace(public_history=False, cycle_ban=False)))

        with patch("spire.host.HostProcess", side_effect=Host) as factory:
            with rt.open(101) as session:
                student = session.host
            self.assertEqual(factory.call_count, 1)
            with rt.open(102) as session:
                teacher = session._start_teacher().host
                self.assertIs(session.host, student)
            with rt.open(103) as session:
                self.assertIs(session._start_teacher().host, teacher)
                self.assertEqual(session._prefix, [])
            self.assertEqual(student.seeds, [(101, 4), (102, 4), (103, 4)])
            self.assertEqual(teacher.seeds, [(102, 4), (103, 4)])
            teacher.alive = False
            with rt.open(104) as session:
                replacement = session._start_teacher().host
                self.assertIsNot(replacement, teacher)
                self.assertIs(session.host, student)
            rt.close()
            rt.close()
            self.assertEqual(factory.call_count, 3)
            self.assertEqual([host.closed for host in (student, teacher, replacement)], [1, 1, 1])

    def test_alignment_reports_reward_action_drift_at_476(self):
        import numpy as np
        from spire.schema import COLUMNS, G, Kind, MsgType, Result

        student_actions = [
            [5, 0, 7, 0, -1, 0, 0], [5, 0, 7, 1, -1, 0, 0],
            [11, 0, 12, 0, -1, 0, 0], [11, 0, 12, 1, -1, 0, 0],
            [11, 0, 12, 2, -1, 0, 0], [13, 0, -1, -1, -1, 0, 0],
        ]
        teacher_actions = student_actions[:-1] + [[11, 0, 12, 3, -1, 0, 0], student_actions[-1]]

        def frame(actions, auto_steps):
            gvals = [0] * len(G)
            gvals[G.KIND], gvals[G.TOTAL_FLOOR] = Kind.REWARD, 40
            return SimpleNamespace(msg_type=MsgType.OBS, step_id=476, result=Result.IN_PROGRESS,
                                   is_terminal=False, gvals=gvals, auto_steps=auto_steps,
                                   n_actions=len(actions), actions=np.array(actions),
                                   table=lambda table: np.zeros((0, len(COLUMNS[table])), dtype=int))

        policy = SimpleNamespace(tokenizer=SimpleNamespace(config=SimpleNamespace(
            public_history=False, cycle_ban=False)))
        session = runtime.Session(None, frame(student_actions, 1), policy, seed=10009)
        session._teacher = runtime.Session(None, frame(teacher_actions, 0), policy, seed=10009)
        with self.assertRaisesRegex(RuntimeError, r"decision 476 \(seed 10009\)") as raised:
            session._check_alignment()
        self.assertIn("auto_steps student=1 teacher=0", str(raised.exception))
        self.assertIn("n_actions student=6 teacher=7", str(raised.exception))
        self.assertIn("actions[5,0] (VERB) student=13 teacher=11", str(raised.exception))
        self.assertIn("actions[6] exists only on teacher", str(raised.exception))
        session._teacher.frame = session.frame = frame([student_actions[-1]], 1)
        session._check_alignment()

    def test_alignment_resolves_card_selection_sources_at_263(self):
        import numpy as np
        from spire.schema import COLUMNS, CardCol, G, Kind, MsgType, Result, Table, VarCol, Verb, Zone

        def frame(src, link, offset):
            cards = np.zeros((src + 1, len(CardCol)), dtype=int)
            cards[src, [CardCol.ZONE, CardCol.POS, CardCol.COUNT, CardCol.CARD_ID,
                        CardCol.UPGRADE_LEVEL, CardCol.VAR_OFF, CardCol.VAR_CNT, CardCol.LINK_ROW, CardCol.AUX]] = (
                Zone.CHOICE, -1, 1, 146, 1, offset, 1, link, 5)
            variables = np.zeros((offset + 1, len(VarCol)), dtype=int)
            variables[offset] = [Table.CARDS, src, -1, 79, 10, 10, 10, 0]
            gvals = [0] * len(G)
            gvals[G.KIND], gvals[G.TOTAL_FLOOR] = Kind.CARD_SELECT, 20
            tables = {t: np.zeros((0, len(COLUMNS[t])), dtype=int) for t in Table}
            tables[Table.CARDS], tables[Table.VARS] = cards, variables
            return SimpleNamespace(msg_type=MsgType.OBS, step_id=263, result=Result.IN_PROGRESS,
                                   is_terminal=False, gvals=gvals, auto_steps=0, n_actions=1,
                                   actions=np.array([[Verb.SELECT_CARD, 0, Table.CARDS, src, -1, 0, 0]]),
                                   table=tables.__getitem__)

        policy = SimpleNamespace(tokenizer=SimpleNamespace(config=SimpleNamespace(
            public_history=False, cycle_ban=False)))
        session = runtime.Session(None, frame(17, 13, 23), policy, seed=10083)
        teacher = runtime.Session(None, frame(18, 14, 24), policy, seed=10083)
        session._teacher = teacher
        session._check_alignment()

        for col, value in ((CardCol.CARD_ID, 303), (CardCol.UPGRADE_LEVEL, 0), (CardCol.SEL_COUNT, 1)):
            with self.subTest(column=col):
                teacher.frame = frame(18, 14, 24)
                teacher.frame.table(Table.CARDS)[18, col] = value
                with self.assertRaisesRegex(RuntimeError, r"seed 10083.*CARDS source differs"):
                    session._check_alignment()
        teacher.frame = frame(17, 13, 23)
        teacher.frame.table(Table.VARS)[23, VarCol.BASE] = 11
        with self.assertRaisesRegex(RuntimeError, r"CARDS source differs"):
            session._check_alignment()
        teacher.frame = frame(18, 14, 24)
        teacher.frame.gvals[G.SEL_MAX] = 2
        with self.assertRaisesRegex(RuntimeError, r"gvals.SEL_MAX"):
            session._check_alignment()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is supplied by the SpireNet environment")
class TorchTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("spire"), "requires the upstream SpireNet checkout")
    def test_training_cache_reuses_samples_across_budgets_and_hyperparameters(self):
        import numpy as np
        from spire.tokenize import Sample

        fixture = Fixture()
        fixture.student = runtime.Policy("original", None, None, "cpu")
        nodes, _ = stages.collect(fixture, [11, 12], max_nodes_per_seed=1, max_decisions=2)
        scores = stages.screen(fixture, nodes, pairs=1, seed=9, bootstrap_samples=5, max_decisions=2, temperature=0)
        empty = np.empty(0, dtype=np.int16)
        sample = Sample(np.array([1], dtype=np.int8), np.array([[2]], dtype=np.int16), empty, empty, empty,
                        (1, 0, 0, 0), history=empty)
        with TemporaryDirectory() as tmp, patch.object(Game, "sample", return_value=sample), patch.object(
            training, "_fit", return_value=("updated", {"updates": 1})
        ) as fit:
            cache = Path(tmp) / "train-cache.pt"
            training.train_arms(fixture, nodes, scores, training.TrainConfig(1), cache_path=cache,
                               cache_all_samples=True)
            self.assertTrue(cache.is_file())
            with patch.object(training, "replay", side_effect=AssertionError("unexpected replay")):
                training.train_arms(fixture, nodes, scores,
                                    training.TrainConfig(2, epochs=2, learning_rate=2e-5, causal_kl=0),
                                    cache_path=cache)
            recreated, action = fit.call_args.args[1][0]
            self.assertEqual((recreated.counts, action), (sample.counts, nodes[0]["teacher_action"]))
            np.testing.assert_array_equal(recreated.raw, sample.raw)
            self.assertIsNone(recreated.ban_cards)
            broken = [dict(nodes[0], replay_hashes=["changed"]), nodes[1]]
            with self.assertRaisesRegex(RuntimeError, "replay drift"):
                training.train_arms(fixture, broken, scores, training.TrainConfig(2), cache_path=cache)
    def test_masked_sft_and_anchor_gradient(self):
        import torch

        student = torch.tensor([[0.0, 2.0, -torch.inf]], requires_grad=True)
        anchor = torch.tensor([[2.0, 0.0, -torch.inf]])
        loss, ce, kl = training.objective(student, torch.tensor([1]), anchor, 0.25)
        self.assertGreater(kl.item(), 0)
        self.assertGreater(loss.item(), ce.item())
        loss.backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertEqual(student.grad[0, 2].item(), 0)
        with self.assertRaisesRegex(ValueError, "legal support"):
            training.objective(student, torch.tensor([2]))

    def test_fit_updates_a_copy_and_preserves_original(self):
        import torch

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Linear(2, 2, bias=False)
                torch.nn.init.zeros_(self.head.weight)

            def forward(self, batch):
                return {"logits": self.head(batch)}

        class TinyTokenizer:
            def collate(self, samples):
                return torch.tensor(samples)

        class TinyPolicy(runtime.Policy):
            def batch(self, samples):
                return self.tokenizer.collate(samples)

        original = Net().eval()
        policy = TinyPolicy(original, TinyTokenizer(), None, "cpu")
        inputs = [[1.0, 0.0]]
        net, report = training._fit(policy, [(inputs[0], 1)], training.TrainConfig(1, epochs=2), 0.1)
        self.assertEqual(report["updates"], 2)
        self.assertGreater(net(torch.tensor(inputs))["logits"][0, 1].item(), 0)
        self.assertTrue(torch.equal(original.head.weight, torch.zeros_like(original.head.weight)))

    @unittest.skipUnless(importlib.util.find_spec("spire"), "requires the upstream SpireNet checkout")
    def test_upstream_host_tokenizer_and_model(self):
        import torch
        from spire.model import ModelConfig, SpireNet
        from spire.synth import FakeHost, FakeHostConfig
        from spire.tokenize import Tokenizer
        from spire.vocab import Vocab, make_synthetic_vocab

        torch.set_num_threads(1)
        vocab = Vocab(make_synthetic_vocab())
        student_tokenizer, teacher_tokenizer = Tokenizer(vocab), Tokenizer(vocab)
        net = SpireNet(student_tokenizer.layout, ModelConfig()).eval()
        student = runtime.Policy(net, student_tokenizer, None, "cpu")
        teacher = runtime.Policy(net, teacher_tokenizer, None, "cpu")
        cfg = FakeHostConfig(min_decisions=3, max_decisions=3, abort_prob=0)
        with FakeHost(vocab, config=cfg) as host, FakeHost(vocab, config=cfg) as peer:
            seed, chars = 123, [2]
            first = host.reset(seed, chars)
            session = runtime.Session(host, first, student,
                                      lambda: runtime.Session(peer, peer.reset(seed, chars), teacher))
            self.assertEqual(session.logits(student), session.logits(teacher))
            reference = session.fingerprint()
            while not session.done:
                session.step(stages._greedy(session.logits(student)))
            self.assertIn(session.outcome()["win"], (True, False))
        with FakeHost(vocab, config=cfg) as replay_host:
            new = runtime.Session(replay_host, replay_host.reset(seed, chars), student)
            self.assertEqual(reference, new.fingerprint())
