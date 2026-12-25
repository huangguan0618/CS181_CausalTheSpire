"""Strict model identity and same-observation SpireHost adapter for clean-kd-v1."""

from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from . import runtime

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "clean-kd-v1"
STUDENT_WIDTHS = dict(d_model=160, n_layers=4, n_heads=8, d_ff=640)
QA_SEED = 900000000001


@dataclass(frozen=True)
class CleanAssets:
    repo: Path
    host_config: Path
    game_dir: Path
    teacher_source: Path
    teacher: Path
    ratings: Path


def local_assets():
    """Resolve the existing artifact snapshot used for bounded engineering QA."""
    repo = ROOT / ".cache/mentor/spirenet-distill/spirenet-v01150"
    teacher_name = "IRONCLAD-s49r4-h18-v97070-ema.pt"
    return CleanAssets(
        repo, repo / "py/configs/hosts/linux.toml", repo / "host/game",
        Path.home() / ".local/share/SpireAdvisor/models" / teacher_name,
        ROOT / ".cache/spire25" / teacher_name,
        ROOT / ".cache/spire25/removal-ratings.json",
    )


def protocol_config():
    return json.loads((ROOT / "configs/clean-kd-v1.json").read_text())


def _hash_files(directory, predicate):
    return {str(path.relative_to(directory)): runtime.sha256(path)
            for path in sorted(directory.rglob("*"))
            if path.is_file() and predicate(path)}


def _source_commit(repo):
    try:
        top = Path(subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--show-toplevel"], text=True,
            stderr=subprocess.DEVNULL).strip()).resolve()
        if top != repo.resolve():
            return None
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _configure(device):
    import torch

    if device.startswith("cuda"):
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
            raise ValueError("deterministic CUDA requires CUBLAS_WORKSPACE_CONFIG")
    runtime.configure_worker(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_default_dtype(torch.float32)


def verify_environment(assets, *, smoke=False):
    """Check pinned artifacts before use and record the exact loaded snapshot.

    The source commit is independently verified only when a checkout exists.
    Otherwise the historical commit is declared and the actual artifacts are
    identified by hashes. Formal verification requires a registered exact lock.
    """
    import numpy
    import torch
    import spire
    from spire.vocab import Catalog
    from spire.host import real_host_spec
    from spire.vocab import Vocab

    cfg = protocol_config()
    env, teacher = cfg["environment"], cfg["teacher"]
    if Path(spire.__file__).resolve().parent != (assets.repo / "py/spire").resolve():
        raise ValueError("PYTHONPATH must select the explicit SpireNet repo")
    runtime.check_game(assets.game_dir)
    for path, expected in (
        (assets.teacher_source, teacher["source_sha256"]),
        (assets.teacher, teacher["ema_sha256"]),
        (assets.ratings, env["removal_ratings_sha256"]),
    ):
        if runtime.sha256(path) != expected:
            raise ValueError(f"pinned artifact digest mismatch: {path}")
    commit = _source_commit(assets.repo)
    if commit is not None and commit != env["commit"]:
        raise ValueError(f"SpireNet upstream commit mismatch: {commit}")
    spec = real_host_spec(assets.host_config)
    if spec.missing():
        raise FileNotFoundError(", ".join(spec.missing()))
    if len(spec.command) != 3 or spec.command[2] != "--serve":
        raise ValueError("expected dotnet SpireHost.dll --serve")
    host_binary = Path(spec.command[1]).resolve()
    if host_binary.name != "SpireHost.dll" or not host_binary.is_file():
        raise ValueError("expected actual SpireHost binary")
    dotnet = shutil.which(spec.command[0])
    if not dotnet:
        raise FileNotFoundError("dotnet runtime unavailable")
    vocab = Vocab.load(spec.vocab)
    catalog = Catalog.load(str(spec.catalog), vocab)
    if f"{vocab.hash & 0xffffffff:08X}" != env["vocab"]:
        raise ValueError("pinned vocabulary mismatch")
    if f"{catalog.hash & 0xffffffff:08X}" != env["catalog"]:
        raise ValueError("pinned catalog mismatch")
    if vocab.game_version != env["game"]:
        raise ValueError("pinned vocabulary game version mismatch")
    packages = sorted({(pkg.metadata["Name"], pkg.version)
                       for pkg in importlib.metadata.distributions()})
    lock = {
        "protocol": PROTOCOL,
        "commit": env["commit"],
        "source_checkout_commit": commit,
        "source_verified": commit == env["commit"],
        "python": sys.version,
        "python_sha256": runtime.sha256(Path(sys.executable).resolve()),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": [list(pkg) for pkg in packages],
        "torch": str(torch.__version__),
        "numpy": str(numpy.__version__),
        "dotnet": [line.partition(" [")[0] for line in
                   subprocess.check_output([dotnet, "--list-runtimes"], text=True).splitlines()],
        "dotnet_sha256": runtime.sha256(dotnet),
        "environment_variables": {name: os.environ.get(name) for name in (
            "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS",
            "MKL_NUM_THREADS", "PYTHONHASHSEED")},
        "host_config_sha256": runtime.sha256(assets.host_config),
        "host_binary_sha256": runtime.sha256(host_binary),
        "host_files": _hash_files(host_binary.parent, lambda p: p.suffix in (".dll", ".json", ".so")),
        "encoder_files": _hash_files(assets.repo / "py/spire", lambda p: p.suffix == ".py"),
        "game_files": _hash_files(assets.game_dir, lambda p: True),
        "vocab_sha256": runtime.sha256(spec.vocab),
        "catalog_sha256": runtime.sha256(spec.catalog),
        "teacher_source_sha256": teacher["source_sha256"],
        "teacher_sha256": teacher["ema_sha256"],
        "removal_ratings_sha256": env["removal_ratings_sha256"],
        "reset_flags": env["reset_flags"],
        "patches": _hash_files(ROOT / "scripts/distill", lambda p: p.suffix == ".patch"),
    }
    # A formal run must compare this complete lock against its preregistration.
    if not smoke:
        registered = cfg["preregistration"]["environment_lock"]
        if registered is None:
            raise ValueError("formal environment lock has not been registered")
        if registered != environment_digest(lock):
            raise ValueError("formal environment differs from registered environment lock")
    return lock


def environment_digest(lock):
    """Canonical SHA-256 independent of JSON indentation and key order."""
    return hashlib.sha256(json.dumps(lock, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _policy(assets, path, device):
    import torch
    from spire.evalpanel import load_policy_net
    from spire.host import real_host_spec
    from spire.removal import load_rule
    from spire.schema import ResetFlag, reset_flags_for

    spec = real_host_spec(assets.host_config)
    os.environ["SPIREHOST_LOCALIZATION"] = str(assets.game_dir.resolve() / "fair-localization-eng.json")
    os.environ["SPIREHOST_GAME_DIR"] = str(assets.game_dir.resolve())
    # Loading a trained checkpoint constructs a temporary random model first.
    # Keep even that operation isolated from callers' CPU RNG.
    with torch.random.fork_rng(devices=[]):
        net, tokenizer, _, extra = load_policy_net(
            path, device=device, vocab_path=spec.vocab, catalog_path=spec.catalog)
    cfg = tokenizer.config
    removal = load_rule(tokenizer.vocab, assets.ratings) if cfg.removal_rule else None
    flags = reset_flags_for(cfg.forecast, calc=cfg.calc, map_in_combat=cfg.route_summary,
                            known_draw_positions=cfg.known_draw_positions, structured_obs=cfg.structured_obs,
                            public_inputs_v2=cfg.public_inputs_v2)
    flags |= int(extra.get("actor_reset_flags") or 0)
    flags &= ~int(ResetFlag.HIDDEN | ResetFlag.ELIDE_UNCHANGED)
    env = protocol_config()["environment"]
    if (flags != env["reset_flags"] or extra["game_version"] != env["game"]
            or f"{extra['vocab_hash'] & 0xffffffff:08X}" != env["vocab"]
            or f"{extra['catalog_hash'] & 0xffffffff:08X}" != env["catalog"]):
        raise ValueError("checkpoint observation identity differs from protocol")
    if not all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError("expected finite FP32 checkpoint parameters")
    return runtime.Policy(net, tokenizer, removal, device), extra, flags


def _teacher(assets, device):
    cfg = protocol_config()["teacher"]
    if runtime.sha256(assets.teacher_source) != cfg["source_sha256"]:
        raise ValueError("teacher source digest mismatch")
    if runtime.sha256(assets.teacher) != cfg["ema_sha256"]:
        raise ValueError("teacher migrated EMA digest mismatch")
    policy, extra, flags = _policy(assets, assets.teacher, device)
    if sum(p.numel() for p in policy.net.parameters()) != cfg["parameters"]:
        raise ValueError("teacher parameter count mismatch")
    policy.net.eval().requires_grad_(False)
    return policy, extra, flags


def tensor_sha256(state_dict):
    """Digest dtype, shape, and the exact contiguous CPU byte representation."""
    digests = {}
    for name, tensor in state_dict.items():
        value = tensor.detach().cpu().contiguous()
        hash_ = hashlib.sha256(json.dumps([str(value.dtype), list(value.shape)]).encode())
        hash_.update(value.numpy().tobytes())
        digests[name] = hash_.hexdigest()
    return digests


def initialize(assets, path, seed, *, smoke=False):
    """Create one fresh Sinit, refusing overwrite or non-protocol seed."""
    import torch
    from spire.evalpanel import load_catalog
    from spire.host import real_host_spec
    from spire.model import SpireNet

    cfg = protocol_config()["student"]
    if seed not in cfg["init_seeds"]:
        raise ValueError("initialization seed not registered in clean-kd-v1")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    lock = verify_environment(assets, smoke=smoke)
    _configure("cpu")
    teacher, teacher_extra, _ = _teacher(assets, "cpu")
    spec = real_host_spec(assets.host_config)
    catalog = load_catalog(str(spec.catalog), teacher.tokenizer.vocab)
    model_config = replace(teacher.net.config, **STUDENT_WIDTHS)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        net = SpireNet(teacher.tokenizer.layout, model_config, catalog)
    count = sum(p.numel() for p in net.parameters())
    if count != cfg["parameters"]:
        raise ValueError(f"student parameter count mismatch: {count}")
    # Inherit only the structure, layout and public-observation configuration.
    extra = {name: deepcopy(teacher_extra[name]) for name in (
        "model_config", "tokenizer", "vocab_hash", "catalog_hash", "game_version",
        "vocab_version", "actor_reset_flags")}
    extra["model_config"].update(STUDENT_WIDTHS)
    extra["vocab"] = str(spec.vocab)
    extra["catalog"] = str(spec.catalog)
    extra["tokenizer"]["removal_ratings"] = str(assets.ratings.resolve())
    report = {"protocol": PROTOCOL, "stage": "Sinit", "init_seed": seed, "qa": bool(smoke),
              "config_sha256": environment_digest(protocol_config()),
              "parameters": count, "tensor_sha256": tensor_sha256(net.state_dict()),
              "environment_lock": lock, "environment_sha256": environment_digest(lock)}
    payload = {"format": 1, "ema": net.state_dict(), "extra": extra,
               "counters": {"version": 0, "updates": 0, "samples_seen": 0}, "report": report}
    with path.open("xb") as stream:
        torch.save(payload, stream)
    return {**report, "checkpoint_sha256": runtime.sha256(path)}


def load_student(assets, path, *, device="cpu"):
    import torch

    cfg = protocol_config()["student"]
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format") != 1 or ck.get("report", {}).get("protocol") != PROTOCOL:
        raise ValueError("student checkpoint must belong to clean-kd-v1")
    if ck["report"].get("tensor_sha256") != tensor_sha256(ck["ema"]):
        raise ValueError("student tensor digest mismatch")
    if ck["report"].get("stage") == "Sinit":
        if ck["counters"] != {"version": 0, "updates": 0, "samples_seen": 0}:
            raise ValueError("Sinit must have zero updates")
        if ck["report"].get("init_seed") not in cfg["init_seeds"]:
            raise ValueError("Sinit seed mismatch")
    policy, extra, _ = _policy(assets, path, device)
    if (sum(p.numel() for p in policy.net.parameters()) != cfg["parameters"]
            or any(extra["model_config"].get(name) != width for name, width in STUDENT_WIDTHS.items())):
        raise ValueError("incorrect 4M student architecture")
    policy.net.eval()
    return policy, extra


def open_runtime(assets, student_path, log_dir, *, device="cpu", smoke=False):
    """Return the existing Session interface over a verified shared encoder."""
    from spire.actor import parse_lineup
    from spire.host import HostConfig, real_host_spec

    lock = verify_environment(assets, smoke=smoke)
    if not smoke:
        import torch
        report = torch.load(student_path, map_location="cpu", weights_only=True)["report"]
        if report.get("qa") is not False:
            raise ValueError("formal runtime requires an explicitly non-QA student checkpoint")
    _configure(device)
    student, student_extra = load_student(assets, student_path, device=device)
    teacher, teacher_extra, flags = _teacher(assets, device)
    # Portable path values differ between source and cache; all other observation
    # settings and the model's non-width feature configuration must match.
    expected = deepcopy(teacher_extra)
    expected["tokenizer"]["removal_ratings"] = str(assets.ratings.resolve())
    runtime.check_same_observation(student_extra, expected, flags, flags, STUDENT_WIDTHS)
    teacher = replace(teacher, tokenizer=student.tokenizer, removal=student.removal)

    # Reuse the real-host session logic, including the shared NumPy encoder,
    # history and cycle masking, rather than maintaining another rollout driver.
    rt = runtime.SpireRuntime.__new__(runtime.SpireRuntime)
    rt.student, rt.student_extra, rt.teacher = student, student_extra, teacher
    env_cfg = protocol_config()["environment"]
    rt.character, rt.ascension = env_cfg["character"], env_cfg["ascension"]
    rt.characters = parse_lineup(rt.character, student.tokenizer.vocab)
    rt.flags = rt.teacher_flags = flags
    rt.same_observation = True
    spec = real_host_spec(assets.host_config)
    env = {**os.environ, **(spec.env or {}), "SPIREHOST_GAME_DIR": str(assets.game_dir.resolve()),
           "SPIREHOST_LOCALIZATION": str(assets.game_dir.resolve() / "fair-localization-eng.json")}
    env.pop("SPIREHOST_DISABLE_BOWLER_HAT_ORDER_FIX", None)
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    rt.host_config = HostConfig(command=spec.command, env=env, max_restarts=0, verify_hashes=True,
                                log_path=str(log_dir / "host.stderr.log"),
                                expected_hashes=(student_extra["vocab_hash"], student_extra["catalog_hash"]))
    rt._hosts, rt._session_open = {}, False
    rt.provenance = {"commit": lock["commit"], "source_verified": lock["source_verified"], "game": env_cfg["game"],
                     "game_sha256": env_cfg["game_sha256"],
                     "student_sha256": runtime.sha256(student_path),
                     "teacher_sha256": lock["teacher_sha256"], "teacher_reset_flags": flags,
                     "vocab_hash": student_extra["vocab_hash"], "catalog_hash": student_extra["catalog_hash"],
                     "reset_flags": flags, "removal_ratings_sha256": lock["removal_ratings_sha256"],
                     "host_command": list(spec.command), "environment_lock": lock, "smoke": smoke}
    return rt
