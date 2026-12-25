"""Extract compact evidence from the original local receipt mirror."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def outcomes(root):
    formal = root / "course-formal"
    full = root / "course-r4signed"
    segments = [
        (root / "course-next/play", ["ScratchU"], 1, 513),
        (formal / "play", read(formal / "plan.json"), 1, 513),
        (full / "refs/play", ["R3", "R4", "R4U"], 1, 513),
        (full / "play", read(full / "plan.json"), 1, 513),
        (full / "extension/play", read(full / "extension/plan.json"), 513, 1009),
    ]
    wins, hashes = {}, {}
    for base, arms, start, end in segments:
        panel = digest(base / "manifest.json")
        for arm in arms:
            folder = base / arm
            identity = read(folder / "manifest.json")
            sha = hashes.setdefault(arm, identity["sha256"])
            data = wins.setdefault(arm, {})
            for seed in range(840000 + start, 840000 + end, 16):
                path = folder / f"{seed}.json"
                receipt = read(folder / f"{seed}.receipt.json")
                rows = read(path)
                seeds = [i for i in range(seed, seed+16) if (i, arm) != (840148, "R3PositiveOnly")]
                if (identity != {"arm": arm, "sha256": sha} or receipt["arm"] != arm
                        or receipt["sha256"] != sha or receipt["rows_sha256"] != digest(path)
                        or receipt["manifest_sha256"] != panel or receipt["seeds"] != seeds
                        or sorted(map(int, rows)) != seeds):
                    raise ValueError(path)
                for key, row in rows.items():
                    if (row["cap_timeout"] is not False or type(row["win"]) is not bool
                            or row["seed"] != key or int(key) in data):
                        raise ValueError((path, key))
                    if int(key) <= (841000 if arm in segments[-1][1] else 840500):
                        data[int(key)] = int(row["win"])
    return wins


def interventions(root):
    plan = read(root / "course-formal/plan.json")
    for arm in ("ScratchU", "R3"):
        folder = root / "course-causal" / arm / "games"
        for path in sorted(folder.glob("*/rows.json")):
            receipt = read(path.parent / "receipt.json")
            if (receipt["rows_sha256"] != digest(path) or not receipt["control_verified"]
                    or receipt["parent_sha256"] != plan[arm+"Signed"]["parent_sha256"]):
                raise ValueError(path)
            for row in read(path):
                alt = row["teacher"]
                yield (arm, row["seed"], row["step"], row["id"], row["student_action"],
                       row["teacher_action"], int(row["student"]["win"]), int(alt["win"]), alt["delta"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    wins = outcomes(args.mirror)
    forks = list(interventions(args.mirror))
    if len(forks) != 3832 or len(wins) != 19:
        raise ValueError("Incomplete mirror")
    args.output.mkdir()
    with (args.output / "games.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", *wins])
        for seed in range(840001, 841001):
            writer.writerow([seed, *[d.get(seed, "") for d in wins.values()]])
    with (args.output / "forks.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["student", "seed", "step", "node", "student_action", "teacher_action",
                         "original_win", "intervention_win", "delta"])
        writer.writerows(forks)


if __name__ == "__main__":
    main()
