"""Collection, paired screening, balanced selection, and independent evaluation."""

from contextlib import contextmanager
import hashlib
import json
import math
import random
from time import monotonic

from counterspire.paired_run_compare import _bootstrap_ci, compare_run_outcomes


CHARACTERS = ("IRONCLAD", "SILENT")
ARMS = ("baseline", "random_sft", "confidence_sft", "causal_sft")


def _seeds(seeds, minimum=1):
    seeds = list(seeds)
    if (len(seeds) < minimum or len(seeds) != len(set(seeds))
            or any(type(seed) is not int or not 0 <= seed < 2**64 for seed in seeds)):
        raise ValueError(f"need at least {minimum} unique uint64 seeds")
    return seeds


def _score(session, policy):
    scores = [None if value is None else float(value) for value in session.logits(policy)]
    if not any(x is not None for x in scores) or any(x is not None and not math.isfinite(x) for x in scores):
        raise ValueError("expected finite logits on at least one legal row and None on masked rows")
    return scores


def _greedy(scores):
    return max((i for i, x in enumerate(scores) if x is not None), key=scores.__getitem__)


def _weights(scores, temperature=1.0):
    best = scores[_greedy(scores)]
    return [0.0 if x is None else math.exp((x - best) / temperature) for x in scores]


def _sample(scores, rng, temperature):
    if temperature == 0:
        return _greedy(scores)
    weights = _weights(scores, temperature)
    threshold = rng.random() * sum(weights)
    last = _greedy(scores)
    for i, weight in enumerate(weights):
        if weight:
            last = i
            threshold -= weight
            if threshold < 0:
                return i
    return last


def _outcome(session, seed, *, allow_cap_timeout=False):
    if allow_cap_timeout:
        try:
            raw = session.outcome(allow_cap_timeout=True)
        except TypeError:
            raw = session.outcome()
    else:
        raw = session.outcome()
    if type(raw["win"]) is not bool or not math.isfinite(raw["floor"]) or raw["floor"] < 0:
        raise ValueError("runtime did not supply a valid terminal outcome")
    out = {"seed": str(seed), **{key: raw[key] for key in ("win", "floor")}}
    if allow_cap_timeout:
        out["cap_timeout"] = bool(raw.get("cap_timeout", False))
    return out


def _finish(session, policy, seed, max_decisions, *, rng=None, temperature=0, record_cap_timeout=False):
    for _ in range(max_decisions):
        if session.done:
            break
        session.step(_sample(_score(session, policy), rng, temperature))
    if not session.done:
        if record_cap_timeout:
            return {"seed": str(seed), "win": False, "floor": int(session.position["floor"]),
                    "cap_timeout": True}
        raise RuntimeError(f"run {seed} exceeded the decision limit; not counted as a loss")
    return _outcome(session, seed, allow_cap_timeout=record_cap_timeout)


def _node_id(runtime, seed, prefix):
    key = [runtime.character, runtime.ascension, seed, prefix, runtime.provenance]
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def collect(runtime, seeds, *, max_nodes_per_seed, max_decisions, only_losing_runs=False, sample_seed=None):
    """Record greedy disagreements and the deterministic RESET/STEP recipe."""
    if runtime.character not in CHARACTERS or max_nodes_per_seed < 1 or max_decisions < 1:
        raise ValueError("invalid character or collection limits")
    nodes, runs = [], []
    for seed in _seeds(seeds):
        baseline = None
        if only_losing_runs:
            baseline_actions = []
            with runtime.open(seed) as game:
                while not game.done and len(baseline_actions) < max_decisions:
                    action = _greedy(_score(game, runtime.student))
                    game.step(action)
                    baseline_actions.append(action)
                baseline = _finish(game, runtime.student, seed, 0)
            if baseline["win"]:
                runs.append({**baseline, "decisions": len(baseline_actions), "trainable_disagreements": 0})
                continue
        prefix, hashes, candidates = [], [], []
        with runtime.open(seed) as game:
            while not game.done and len(prefix) < max_decisions:
                hashes.append(game.fingerprint())
                student, teacher = _score(game, runtime.student), _score(game, runtime.teacher)
                if len(student) != len(teacher):
                    raise ValueError("teacher and student action rows do not align")
                action, target = _greedy(student), _greedy(teacher)
                if action != target and student[target] is not None:
                    candidates.append({
                        "step": len(prefix), "student_action": action, "teacher_action": target,
                        "student_logits": student, "teacher_logits": teacher,
                        "teacher_confidence": 1 / sum(_weights(teacher)),
                        **getattr(game, "position", {}),
                    })
                game.step(action)
                prefix.append(action)
            run = _finish(game, runtime.student, seed, 0)
        if baseline is not None and (run != baseline or prefix != baseline_actions):
            raise RuntimeError(f"student trajectory changed during collection replay for seed {seed}")
        count = min(max_nodes_per_seed, len(candidates))
        if sample_seed is not None:
            indices = sorted(random.Random(f"{sample_seed}:{seed}").sample(range(len(candidates)), count))
        elif count == 1:
            indices = [(len(candidates) - 1) // 2]
        else:
            indices = [i * (len(candidates) - 1) // (count - 1) for i in range(count)]
        for index in indices:
            node = candidates[index]
            step = node["step"]
            nodes.append({
                **node, "id": _node_id(runtime, seed, prefix[:step]), "character": runtime.character,
                "ascension": runtime.ascension, "seed": seed, "prefix": prefix[:step],
                "replay_hashes": hashes[:step + 1], "provenance": runtime.provenance,
                "student_win": run["win"], "student_floor": run["floor"],
            })
        runs.append({**run, "decisions": len(prefix), "trainable_disagreements": len(candidates)})
    return nodes, runs


@contextmanager
def replay(runtime, node):
    """Recreate the intervention state and refuse divergent prefixes."""
    if (node["character"] != runtime.character or node["ascension"] != runtime.ascension
            or node["provenance"] != runtime.provenance
            or node["id"] != _node_id(runtime, node["seed"], node["prefix"])):
        raise ValueError("node provenance does not match the runtime")
    prefix, hashes = node["prefix"], node["replay_hashes"]
    if len(hashes) != len(prefix) + 1:
        raise ValueError("node must carry one replay hash per decision through the target")
    with runtime.open(node["seed"]) as game:
        restore = getattr(game, "restore_replay_frame", None)
        for i, expected in enumerate(hashes):
            actual = game.fingerprint()
            if game.done or (actual != expected and (restore is None or not restore(expected))):
                raise RuntimeError(f"replay drift for node {node['id']} at decision {i} (seed {node['seed']}): "
                                   f"expected {expected}, got {actual}")
            if i < len(prefix):
                game.step(prefix[i])
        yield game


def validate_screen(pairs, bootstrap_samples, max_decisions, min_gain, min_ci, temperature,
                    reuse_student_outcome=False, verify_student_rate=0.05):
    greedy = pairs == 1 and temperature == 0
    stochastic = pairs >= 2 and math.isfinite(temperature) and temperature > 0
    if (not (greedy or stochastic) or bootstrap_samples < 1 or max_decisions < 1
            or not -1 <= min_gain <= 1 or (min_ci is not None and not -1 <= min_ci <= 1)):
        raise ValueError("screening needs one greedy pair or >=2 stochastic pairs, positive limits, and valid thresholds")
    if not 0 <= verify_student_rate <= 1:
        raise ValueError("student verification rate must be between 0 and 1")
    if reuse_student_outcome and not greedy:
        raise ValueError("student outcome reuse requires one greedy pair")


def screen(runtime, nodes, *, pairs, seed, bootstrap_samples, max_decisions,
           min_gain=0.0, min_ci=None, temperature=1.0, reuse_student_outcome=False,
           verify_student_rate=0.05, only_losing_runs=False):
    """Pair student continuations from a verified state, sharing each policy RNG seed."""
    validate_screen(pairs, bootstrap_samples, max_decisions, min_gain, min_ci, temperature,
                    reuse_student_outcome, verify_student_rate)
    results = []
    for node in nodes:
        if only_losing_runs and node.get("student_win") is True:
            continue
        if node["student_action"] == node["teacher_action"]:
            raise ValueError("counterfactual node requires distinct intervention rows")
        baseline = None
        verify = False
        if reuse_student_outcome and {"student_win", "student_floor"} <= node.keys():
            win, floor = node["student_win"], node["student_floor"]
            if type(win) is not bool or type(floor) is not int or floor < 0:
                raise ValueError(f"invalid collected student outcome for node {node['id']}")
            baseline = {"seed": str(node["seed"]), "win": win, "floor": floor}
            digest = hashlib.sha256(node["id"].encode()).digest()
            verify = int.from_bytes(digest, "big") < verify_student_rate * 2**256
        node_rng = random.Random(f"{seed}:{node['id']}")
        paired = []
        for _ in range(pairs):
            policy_seed = node_rng.getrandbits(64)
            outcomes = {}
            for kind in ("student", "teacher"):
                if kind == "student" and baseline is not None and not verify:
                    outcomes[kind] = baseline
                else:
                    with replay(runtime, node) as game:
                        game.step(node[f"{kind}_action"])
                        outcomes[kind] = _finish(game, runtime.student, node["seed"], max_decisions - 1,
                                                 rng=random.Random(policy_seed), temperature=temperature)
                    if kind == "student" and verify and outcomes[kind] != baseline:
                        raise RuntimeError(f"student outcome mismatch for node {node['id']}: "
                                           f"collected {baseline}, replayed {outcomes[kind]}")
            paired.append({"policy_seed": policy_seed, **outcomes})
        differences = [int(p["teacher"]["win"]) - int(p["student"]["win"]) for p in paired]
        gain = differences[0] if pairs == 1 else sum(differences) / pairs
        ci = [gain, gain] if pairs == 1 else _bootstrap_ci(differences, bootstrap_samples, node_rng.getrandbits(64))
        if pairs == 1:
            student, teacher = paired[0]["student"], paired[0]["teacher"]
            outcome = {"student_win": student["win"], "teacher_win": teacher["win"],
                       "floor_gain": teacher["floor"] - student["floor"]}
        else:
            outcome = {}
        results.append({**outcome, "id": node["id"], "pairs": paired, "win_gain": gain, "win_gain_ci": ci,
                        "temperature": temperature, "eligible": gain > min_gain and
                        (min_ci is None or ci[0] > min_ci)})
    return results


def select(nodes, scored, budget, seed, *, min_gain=None, min_floor_gain=None, min_ci=None):
    """Use exactly the same unique-node budget in all SFT arms, or fail."""
    node_by_id = {node["id"]: node for node in nodes}
    score_by_id = {row["id"]: row for row in scored}
    if (len(node_by_id) != len(nodes) or len(score_by_id) != len(scored)
            or not score_by_id.keys() <= node_by_id.keys()):
        raise ValueError("duplicate or unmatched node IDs")
    def eligible(row):
        gain = row["win_gain"]
        positive = row["eligible"] if min_gain is None else gain > min_gain
        floor_positive = (min_floor_gain is not None and gain == 0
                          and "floor_gain" in row and row["floor_gain"] >= min_floor_gain)
        return (positive or floor_positive) and (min_ci is None or row["win_gain_ci"][0] > min_ci)

    causal = sorted((row for row in scored if eligible(row)),
                    key=lambda row: (-row["win_gain"], -row["win_gain_ci"][0], row["id"]))
    if budget < 1 or len(causal) < budget:
        raise ValueError(f"requested budget {budget}, but {len(causal)} causal nodes qualified")
    return {
        1: [node_by_id[node_id] for node_id in random.Random(seed).sample(sorted(node_by_id), budget)],
        2: sorted(nodes, key=lambda node: (-node["teacher_confidence"], node["id"]))[:budget],
        3: [node_by_id[row["id"]] for row in causal[:budget]],
    }


def evaluate(runtime, seeds, policies, *, max_decisions, excluded_seeds):
    """Evaluate every policy greedily on the exact same independent seed panel."""
    seeds = _seeds(seeds, 2)
    if max_decisions < 1 or policies.keys() != set(range(len(ARMS))):
        raise ValueError("need all four arms and a positive decision limit")
    if set(seeds) & set(excluded_seeds):
        raise ValueError("evaluation seeds overlap the collection panel")
    runs = {arm: [] for arm in policies}
    for seed in seeds:
        for arm, policy in policies.items():
            runs[arm].append(evaluate_policy(runtime, seed, policy, max_decisions))
    return runs


def evaluate_policy(runtime, seed, policy, max_decisions, *, record_cap_timeout=False):
    with runtime.open(seed) as game:
        return _finish(game, policy, seed, max_decisions, record_cap_timeout=record_cap_timeout)


def smoke(runtime, seeds, *, max_decisions):
    """Run the student while measuring teacher disagreements on the same states."""
    if max_decisions < 1:
        raise ValueError("need a positive decision limit")
    runs = []
    for seed in _seeds(seeds):
        started = monotonic()
        decisions = disagreements = trainable = 0
        with runtime.open(seed) as game:
            while not game.done and decisions < max_decisions:
                student, teacher = _score(game, runtime.student), _score(game, runtime.teacher)
                if len(student) != len(teacher):
                    raise ValueError("teacher and student action rows do not align")
                action, target = _greedy(student), _greedy(teacher)
                disagreements += action != target
                trainable += action != target and student[target] is not None
                game.step(action)
                decisions += 1
            result = _finish(game, runtime.student, seed, 0)
        runs.append({**result, "seconds": monotonic() - started, "decisions": decisions,
                     "disagreements": disagreements, "trainable_disagreements": trainable})
    return runs


def summarize(arm_paths, *, bootstrap_samples=10000, seed=0):
    """Apply the existing counterspire paired-seed statistics against Arm 0."""
    if arm_paths.keys() != set(range(len(ARMS))):
        raise ValueError("need a run file for each of the four arms")
    summaries = {ARMS[arm]: compare_run_outcomes(arm_paths[0], arm_paths[arm], bootstrap_samples, seed)
                 for arm in range(len(ARMS))}
    return summaries
