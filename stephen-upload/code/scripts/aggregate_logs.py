"""Build results tables from raw run logs.

Usage: python3 scripts/aggregate_logs.py LABEL=logs/<run_id> [LABEL=logs/<run_id> ...]

Each question log already holds its score, so this works for runs that
stopped early too. Prints one row per (label, family, memory size, budget)
with accuracy as mean ± sd across repeats, stale rate, and mean write tokens.
"""
import glob
import json
import os
import statistics
import sys
from collections import defaultdict


def load(d):
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        try:
            yield json.load(open(f))
        except (OSError, json.JSONDecodeError):
            continue


def size_key(group):
    digits = "".join(c for c in group if c.isdigit())
    return int(digits or 0)


def main(args):
    rows = []
    for arg in args:
        label, d = arg.split("=", 1)
        qs = defaultdict(lambda: defaultdict(list))  # key -> rep -> [correct]
        stale = defaultdict(list)
        writes = defaultdict(list)  # group -> tokens
        task_group = {}
        logs = list(load(d))
        for j in logs:
            if j.get("kind") == "question":
                task_group[j["task"]] = (j["family"], j["group"])
        for j in logs:
            if j.get("kind") == "question":
                key = (j["family"], j["group"], j["budget"])
                qs[key][j["rep"]].append(j["correct"])
                stale[key].append(j["stale"])
            elif j.get("kind") == "write" and j["task"] in task_group:
                writes[task_group[j["task"]]].append(j.get("tokens") or 0)
        for key, reps in qs.items():
            per_rep = [sum(v) / len(v) for v in reps.values()]
            n = sum(len(v) for v in reps.values())
            sd = statistics.stdev(per_rep) if len(per_rep) > 1 else 0.0
            w = writes.get((key[0], key[1]), [])
            rows.append((label, key[0], key[1], key[2], n,
                         statistics.mean(per_rep) * 100, sd * 100,
                         sum(stale[key]) / len(stale[key]) * 100,
                         statistics.mean(w) if w else 0))
    rows.sort(key=lambda r: (r[1], size_key(r[2]), r[3], r[0]))
    print(f"{'arm':<16}{'family':<9}{'memory':<8}{'budget':>6}{'n':>4}"
          f"{'acc %':>8}{'± sd':>6}{'stale %':>9}{'write_tk':>10}")
    for r in rows:
        print(f"{r[0]:<16}{r[1]:<9}{r[2]:<8}{r[3]:>6}{r[4]:>4}"
              f"{r[5]:>8.1f}{r[6]:>6.1f}{r[7]:>9.1f}{r[8]:>10.0f}")


if __name__ == "__main__":
    main(sys.argv[1:])
