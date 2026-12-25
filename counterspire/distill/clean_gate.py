"""Fail-closed launch prerequisites for the clean KD protocol."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import math

from . import parallel, runtime

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs/clean-kd-v1.json"
FROZEN_DIGEST = "96a4c39a908a0d891d63acb6ffcd9bb539f6562874ba24cabab09544ab1b61f9"


def code_digest():
    """Canonical digest of the actual repository execution sources, including adapters."""
    paths = []
    for folder in ("counterspire", "scripts/distill", "native"):
        paths.extend(p for p in (ROOT / folder).rglob("*")
                     if p.is_file() and p.suffix in (".py", ".rs", ".c", ".cpp", ".h", ".sh", ".cs"))
    entries = {str(p.relative_to(ROOT)): runtime.sha256(p) for p in sorted(paths)}
    return hashlib.sha256(parallel.encode(entries)).hexdigest()


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def load_authorized_plan(config, *, require_launch=True):
    """Validate launch, frozen protocol and registration before opening any model/trajectory."""
    from .clean_plan import load_plan, panel_manifest_digest

    if config.get("protocol") != "clean-kd-v1" or (require_launch and config.get("launch_allowed") is not True):
        raise PermissionError("clean-kd-v1 launch is disabled pending preregistration")
    core = deepcopy({k: v for k, v in config.items() if k not in ("status", "launch_allowed", "preregistration")})
    eval_config = core.get("evaluation", {})
    confirmation_games = eval_config.pop("confirmation_games", None)
    if hashlib.sha256(parallel.encode(core)).hexdigest() != FROZEN_DIGEST:
        raise ValueError("frozen clean KD settings changed")
    prereg = config.get("preregistration", {})
    if (not isinstance(prereg.get("game_seed_manifest"), str)
            or not all(isinstance(prereg.get(key), str) and len(prereg[key]) == 64
                       for key in ("environment_lock", "code_digest"))
            or not _positive(prereg.get("minimum_useful_gain_pp"))
            or not isinstance(confirmation_games, int)
            or isinstance(confirmation_games, bool)
            or confirmation_games <= 0):
        raise PermissionError("missing required final registration fields")
    path = Path(prereg["game_seed_manifest"])
    if not path.is_absolute():
        path = ROOT / path
    plan = load_plan(path)
    if (len(plan["panels"]["W"]) != config["warm_start"]["games"]
            or len(plan["panels"]["G"]) != config["distillation"]["games_per_start"]
            or len(plan["panels"]["E"]) != confirmation_games
            or not plan["panels"]["C"] or not plan["panels"]["Vdev"]):
        raise PermissionError("registered panels incomplete or inconsistent with protocol sizes")
    expected = prereg.get("game_seed_manifest_sha256")
    if expected is None or panel_manifest_digest(plan) != expected:
        raise PermissionError("registration must pin canonical game seed manifest SHA-256")
    if (prereg["minimum_useful_gain_pp"] != plan["power"]["minimum_useful_gain_pp"]
            or confirmation_games != plan["power"]["confirmation_games"]):
        raise ValueError("preregistered power plan differs")
    from .clean_model import environment_digest
    if not isinstance(prereg.get("environment_lock_path"), str):
        raise PermissionError("registered environment lock artifact missing")
    lock_path = Path(prereg["environment_lock_path"])
    if not lock_path.is_absolute():
        lock_path = ROOT / lock_path
    if environment_digest(json.loads(lock_path.read_bytes())) != prereg["environment_lock"]:
        raise PermissionError("registered environment lock artifact digest differs")
    if prereg["code_digest"] != code_digest():
        raise PermissionError("registered code digest differs from execution sources")
    return plan


def authorize(config, *, stage, start, seeds, assets):
    """Authorize an exact stage and full registered panel against the actual environment."""
    from .clean_model import verify_environment, environment_digest

    plan = load_authorized_plan(config)
    stage_panels = {"init": None, "collect-W": "W", "collect-G": "G", "collect-C": "C",
                    "warm": "W", "distill": "G", "label": "G", "mechanism": "C", "evaluate": "E", "evaluate-dev": "Vdev"}
    if stage not in stage_panels:
        raise ValueError(f"unknown gated stage {stage}")
    panel = stage_panels[stage]
    if stage not in ("evaluate", "evaluate-dev") and start not in plan["starts"]:
        raise ValueError("unregistered initialization seed")
    if list(seeds) != ([] if panel is None else plan["panels"][panel]):
        raise ValueError(f"{stage} requires the exact ordered registered panel")
    lock = verify_environment(assets, smoke=False)
    if environment_digest(lock) != config["preregistration"]["environment_lock"]:
        raise PermissionError("registered environment lock differs from actual environment")
    return plan


def verify_registration(config, assets):
    """Read-only verification independent of the launch flag."""
    from .clean_model import verify_environment, environment_digest

    plan = load_authorized_plan(config, require_launch=False)
    lock = verify_environment(assets, smoke=True)
    if environment_digest(lock) != config["preregistration"]["environment_lock"]:
        raise PermissionError("live environment differs from registered environment lock")
    return {"protocol": config["protocol"], "launch_allowed": config["launch_allowed"],
            "panel_counts": {key: len(panel) for key, panel in plan["panels"].items()},
            "code_digest": code_digest(), "environment_digest": environment_digest(lock),
            "source_verified": lock["source_verified"]}
