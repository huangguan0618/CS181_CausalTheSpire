"""One fresh nonpanel R3 game and two terminal-checked paired interventions."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import torch

from counterspire.distill import runtime, stages
from scripts.course import branch_replay, mille_low
from scripts.distill import cf_audit


R3_SHA = "c53fc01f934d81abe2e77b5b3621eb69b14ffd63deeea954e20296c83c8d4f87"
TEACHER_SHA = "c8a7ca1c4192d51245db76fada53df00b3df8d19988e36d21cc34904939ceae0"
SEED = 930001
LIMIT = 10_000


def emit(event, **payload):
    print(json.dumps({"event": event, **payload}, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--host-logs", required=True, type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("the launcher must expose exactly one spare GPU")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.cuda.set_per_process_memory_fraction(.07, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.host_logs.mkdir()
    settings = cf_audit.setup(args.workspace.resolve())
    settings["student"] = args.workspace / "runs/sameobs-4m-r3-full/trained/arm-4.pt"
    if any(runtime.sha256(settings[key]) != digest
           for key, digest in (("student", R3_SHA), ("teacher", TEACHER_SHA))):
        raise ValueError("R3 or teacher checkpoint receipt mismatch")
    loader = mille_low.patient_loader(cf_audit.prior.load_runtime)
    started = monotonic()
    with closing(loader(settings, "cuda:0", args.host_logs)) as rt:
        emit("runtime_loaded", seconds=monotonic() - started, seed=SEED,
             cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
             gpu=torch.cuda.get_device_name(0), torch_version=torch.__version__,
             provenance=rt.provenance, native_tokenizer=bool(rt.student.tokenizer.native))
        started = monotonic()
        nodes, (run,) = stages.collect(rt, [SEED], max_nodes_per_seed=2, max_decisions=LIMIT)
        natural_seconds = monotonic() - started
        emit("natural_terminal", seconds=natural_seconds, **run,
             selected_steps=[node["step"] for node in nodes])
        if len(nodes) != 2:
            raise RuntimeError("the fresh seed supplied fewer than two eligible disagreements")
        natural = {
            node["id"]: dict(run, id=node["id"], cap_timeout=False, student_sha256=R3_SHA,
                             provenance=rt.provenance, character=rt.character, ascension=rt.ascension)
            for node in nodes
        }
        rt.close()
        raw_rollout = branch_replay.rollout

        def paired(mode, verify_scalar):
            paired_start = monotonic()

            def timed_rollout(*args, **kwargs):
                suffix_start = monotonic()
                emit("prefixes_verified", mode=mode, seconds=suffix_start - paired_start)
                result = raw_rollout(*args, **kwargs)
                emit("suffixes_terminal", mode=mode, seconds=monotonic() - suffix_start,
                     cap_count=sum(row["cap_timeout"] for row in result.values()))
                return result

            with patch.object(branch_replay, "rollout", timed_rollout):
                result = branch_replay.paired_batch(
                    rt, nodes, natural, student_sha=R3_SHA, teacher_sha=TEACHER_SHA,
                    out=args.host_logs, limit=LIMIT, verify_scalar=verify_scalar)
            compact = [{key: row[key] for key in ("id", "seed", "step", "student_action", "action",
                                                  "decisions", "floor", "cap", "win", "fingerprint")}
                       for row in result.values()]
            emit("paired_terminal", mode=mode, seconds=monotonic() - paired_start, records=compact)
            if any(row["cap"] is not None for row in compact):
                raise RuntimeError("the pilot did not reach every natural terminal")
            return compact

        checked = paired("batch_with_scalar_verification", True)
        fast = paired("batch_without_scalar_verification", False)
        if checked != fast:
            raise RuntimeError("batched terminal records differ from the scalar-verified pass")
        emit("pilot_complete", natural_seconds=natural_seconds,
             cuda_peak_mib=torch.cuda.max_memory_reserved() / 2**20,
             scalar_step_parity_verified=True, terminal_records_exact_match=True)


if __name__ == "__main__":
    main()
