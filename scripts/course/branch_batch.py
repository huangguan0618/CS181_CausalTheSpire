"""Batch greedy student continuations from already-replayed intervention states."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from counterspire.distill import stages, vector
from counterspire.distill.runtime import GAME_SEED_LIMIT


@dataclass(frozen=True)
class Branch:
    id: str
    game: object
    action: int
    fingerprint: str


def rollout(branches, policy, *, limit, replay=None, verify_scalar=False, control_prefix=None):
    """Consume 1–64 reached sessions and return compact records keyed by branch ID.

    The caller owns the sessions and can reuse an original game seed across
    independent hosts. The decision limit includes the forced intervention.
    Optional scalar verification checks every continuation choice before stepping.
    Outer and host caps have a missing win outcome.
    """
    branches = tuple(branches)
    if not 1 <= len(branches) <= 64 or type(limit) is not int or limit < 1:
        raise ValueError("need 1–64 branches and a positive decision limit")
    if any(not isinstance(branch.id, str) or not branch.id for branch in branches):
        raise ValueError("branch IDs must be nonempty strings")
    if len({branch.id for branch in branches}) != len(branches):
        raise ValueError("duplicate branch IDs")
    if len({id(branch.game.host) for branch in branches}) != len(branches):
        raise ValueError("branches must use independent hosts")

    for branch in branches:
        game = branch.game
        if getattr(game, "_teacher", None) is not None or getattr(game, "_start_teacher", None) is not None:
            raise ValueError(f"branch {branch.id} requires a student-only session")
        if game.tokenizer is not policy.tokenizer:
            raise ValueError(f"policy tokenizer mismatch for branch {branch.id}")
        if type(game.seed) is not int or not 0 <= game.seed < GAME_SEED_LIMIT:
            raise ValueError(f"invalid host seed for branch {branch.id}")
        if (not branch.fingerprint or game.done or game.fingerprint() != branch.fingerprint
                or type(branch.action) is not int or not 0 <= branch.action < game.frame.n_actions):
            raise ValueError(f"branch {branch.id} must start at its expected live decision with a legal action")

    if control_prefix is not None:
        trace = list(control_prefix) + [branches[-1].action]
    decisions = [1] * len(branches)
    with ThreadPoolExecutor(max_workers=len(branches)) as pool:
        list(pool.map(vector._step, [(branch.game, branch.action) for branch in branches]))
        for _ in range(1, limit):
            active = [index for index, branch in enumerate(branches) if not branch.game.done]
            if not active:
                break
            samples = [branches[index].game.sample(policy) for index in active]
            rows = vector._batch(policy, samples, replay=replay)
            steps = []
            for index, sample, (scores, _, _, _) in zip(active, samples, rows, strict=True):
                branch = branches[index]
                action = int(scores.argmax())
                if verify_scalar:
                    scalar_action = int(vector._batch(policy, [sample])[0][0].argmax())
                    if action != scalar_action:
                        raise RuntimeError(f"scalar parity drift for branch {branch.id} at suffix decision "
                                           f"{decisions[index]}: batched {action}, scalar {scalar_action}")
                if control_prefix is not None and index == len(branches)-1:
                    trace.append(action)
                steps.append((branch.game, action))
            list(pool.map(vector._step, steps))
            for index in active:
                decisions[index] += 1

    records = {}
    for branch, count in zip(branches, decisions, strict=True):
        game = branch.game
        if game.done:
            outcome = stages._outcome(game, game.seed, allow_cap_timeout=True)
            cap = "host" if outcome["cap_timeout"] else None
            win, floor = outcome["win"], int(outcome["floor"])
        else:
            cap = "suffix"
            win, floor = None, int(game.position["floor"])
        records[branch.id] = {"id": branch.id, "seed": str(game.seed), "action": branch.action,
                              "decisions": count, "floor": floor, "win": win if cap is None else None,
                              "cap_timeout": cap is not None, "cap": cap, "fingerprint": game.fingerprint()}
    if control_prefix is not None:
        import hashlib
        records[branches[-1].id]['action_hash'] = hashlib.sha256(str(trace).encode()).hexdigest()
    return records
