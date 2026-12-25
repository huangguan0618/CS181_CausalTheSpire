"""R2 frozen student. Sample eight disagreements per trajectory before inspecting outcomes."""
from functools import partial
from multiprocessing.util import Finalize
from pathlib import Path
import argparse
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from counterspire.distill import parallel, runtime, stages
from scripts.distill import run as prior


def setup(workspace):
    repo = workspace / "spirenet-v01150"
    sys.path.insert(0, str(repo / "py"))
    runs = workspace / "runs"
    source = runs / "ironclad-main-v1"
    return dict(repo=repo, host_config=repo / "py/configs/hosts/linux.toml", game_dir=repo / "host/game",
                character="IRONCLAD", ascension=10, student=runs / "sameobs-4m-r2-full/trained/arm-4.pt",
                teacher=source / "ironclad" / prior.WEIGHTS["IRONCLAD"][1],
                ratings=source / "removal-ratings.json", same_observation=True)


def protocol(settings):
    return {k: runtime.sha256(settings[k]) for k in ("student", "teacher", "host_config", "ratings")}


def one(rt, seed, *, collector=stages.collect):
    from spire.schema import G, Kind
    from counterspire.distill import softkl
    import torch
    nodes, (run,) = collector(rt, [seed], max_nodes_per_seed=8, max_decisions=10000, sample_seed=2401)
    records = []
    for node in nodes:
        with stages.replay(rt, node) as game, torch.no_grad():
            a, b = [game.policy_outputs(p) for p in (rt.student, rt.teacher)]
            s, t = [p["logits"][:, :game.frame.n_actions].float() for p in (a, b)]
            if (not torch.equal(s.isfinite(), t.isfinite()) or
                    [s.argmax().item(), t.argmax().item()] != [node["student_action"], node["teacher_action"]]):
                raise ValueError("actions/support changed during replay")
            kl = max(softkl.kl_rows(s, t, s.isfinite()).item(), 0.)
            values = [p["value"].item() for p in (a, b)]
            macro = int(game.frame.gvals[G.KIND]) not in (Kind.COMBAT, Kind.CARD_SELECT)
            game.step(node["teacher_action"])
            alt = stages._finish(game, rt.student, seed, 9999, record_cap_timeout=True)
        records.append({k: node[k] for k in ("id", "step", "student_action", "teacher_action", "floor")} |
                       dict(kl=kl, values=values, macro=macro, alt=alt, delta=int(alt["win"])-int(run["win"])))
    # The original rollout is the natural arm. Check one deterministic replay in every game.
    if nodes:
        with stages.replay(rt, nodes[0]) as game:
            game.step(nodes[0]["student_action"])
            check = stages._finish(game, rt.student, seed, 9999)
            if (check["win"], check["floor"]) != (run["win"], run["floor"]):
                raise ValueError(f"baseline drift: {seed}")
    return dict(run=run, nodes=records)


def worker(settings, device, log_dir):
    rt = prior.load_runtime(settings, device, log_dir)
    Finalize(None, rt.close, exitpriority=10)
    if os.getenv("SPIRE_FAST_AUDIT") == "1":
        from counterspire.distill import fast_audit
        if os.getenv("SPIRE_AUDIT_GRAPH") == "1":
            from counterspire.distill.vector import Replay
            rt.student.audit_graph = Replay()
        return partial(fast_audit.one, rt)
    return partial(one, rt)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", type=lambda s: s.split(","), default=["cuda:0"])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1 or not args.devices:
        parser.error("need workers and devices")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    return args, setup(args.workspace.resolve())


if __name__ == "__main__":
    args, settings = arguments()
    options = {"batched_teacher": True, "graph": os.getenv("SPIRE_AUDIT_GRAPH") == "1"} if os.getenv("SPIRE_FAST_AUDIT") == "1" else {}
    parallel.run_stage(args.out, "audit", {str(i): i for i in range(51001, 51241)},
                       {**options, **protocol(settings), "version": 1, "sample_seed": 2401, "k": 8},
                       resume=True, workers=args.workers, devices=args.devices, factory=worker, settings=settings)
