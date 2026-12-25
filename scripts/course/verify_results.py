"""Offline verification of the presentation tables, Python standard library only."""
from collections import Counter
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "results"


def load(path):
    return json.loads((ROOT / path).read_bytes())


def table(name):
    with (ROOT / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(value, expected, label):
    if value != expected:
        raise ValueError(f"{label}: {value!r} != {expected!r}")


def main():
    games = table("games.csv")
    check([int(row["seed"]) for row in games], list(range(840001, 841001)), "seeds")
    formal = load("course-formal/paired.json")
    full = load("course-r4signed/paired.json")
    extra = load("course-r4signed/extension/paired.json")
    arms = set(formal["wins"]) | set(full["wins"])
    check(set(games[0]), arms | {"seed"}, "models")
    for arm in sorted(arms):
        for row in games:
            seed = int(row["seed"])
            skipped = seed in formal["excluded"].get(arm, [])
            unplayed = seed > 840500 and arm not in extra["pooled1000"]["wins"]
            allowed = ("",) if skipped or unplayed else ("0", "1")
            check(row[arm] in allowed, True, (arm, seed))

    def panel(rows, report, field):
        for arm, expected in report["wins"].items():
            outcomes = [int(row[arm]) for row in rows if row[arm]]
            count = report.get("n_by_arm", {}).get(arm, len(rows))
            check((sum(outcomes), len(outcomes)), (expected, count), arm)
        for label, stats in report[field].items():
            a, b = label.split(" vs ")
            deltas = Counter(int(r[a]) - int(r[b]) for r in rows if r[a] and r[b])
            check((deltas[1], deltas[-1]), (stats["gained"], stats["lost"]), label)

    panel(games[:500], formal, "signed_posthoc")
    panel(games[:500], formal, "primary")
    panel(games[:500], full, "matched")
    for label, rows in (("first500", games[:500]), ("second500", games[500:]), ("pooled1000", games)):
        panel(rows, extra[label], "matched")
        print(label, extra[label]["wins"])

    forks = table("forks.csv")
    check(len({r["node"] for r in forks}), 3832, "unique interventions")
    check(len(forks), 3832, "intervention count")
    for student, start, end, excluded, positive, negative, active in (
        ("ScratchU", 941001, 941241, {941110}, 83, 42, 73),
        ("R3", 951001, 951241, set(), 68, 49, 65),
    ):
        cohort = [r for r in forks if r["student"] == student]
        check(Counter(int(r["seed"]) for r in cohort),
              Counter({s: 8 for s in set(range(start, end)) - excluded}), student)
        for r in cohort:
            check(int(r["intervention_win"]) - int(r["original_win"]), int(r["delta"]), r["node"])
            check(r["teacher_action"] != r["student_action"], True, r["node"])
        valid = {r["node"]: int(r["delta"]) for r in cohort if int(r["delta"])}
        check(Counter(valid.values()), Counter({1: positive, -1: negative}), student)
        check(len({r["seed"] for r in cohort if int(r["delta"])}), active, student)
        print(student, len(cohort), positive, negative, active)
        if student == "R3":
            probs = load("course-r4p1/p0/probabilities.json")
            check({r["id"]: r["sign"] for r in probs} == valid, True, "P0 node mapping")
            for model, expected in (("R4", 44), ("R4WSigned", 81)):
                hits = sum(r["models"][model]["greedy_action"] == r["target_action"] for r in probs)
                check(hits, expected, model)
                print(model, hits, "/", len(probs))
    print("PASS")


if __name__ == "__main__":
    main()
