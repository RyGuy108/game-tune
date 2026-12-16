"""Make seeded example data for game-tune in examples/data/.

    python examples/make_examples.py

- attempts.csv: 300 learners in grades 4 to 9 answering a fixed sequence of
  math questions, the way a level-based game serves them. Some questions are
  far too easy for the grades that see them.
- pulls.csv: about 20,000 pack openings by 2,000 players over two weeks. The chase
  tier is delivered at half its published rate, two players spend past the
  daily limit and one has a fast losing streak.
- rolls.jsonl: provably fair roll records; one has been tampered with.
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
import sys
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from gametune.packs import commit, load_pack, outcome_for, roll  # noqa: E402

SKILLS = ("multiplication", "fractions", "decimals", "ratios", "equations")


def attempts(rng: random.Random, path: str) -> None:
    items = []
    for k, skill in enumerate(SKILLS):
        for j in range(24):
            # questions are labeled for a grade; difficulty rises with the label
            grade_label = 4 + (k + j // 6) % 6
            d = -2.5 + 0.55 * (grade_label - 4) + rng.gauss(0, 0.4)
            if j % 8 == 0:
                d -= 2.0          # a handful that are much easier than their label
            items.append((f"{skill[:4]}-{j:02d}", skill, d))
    t = 0
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["learner", "item", "skill", "correct", "grade", "t"])
        for s in range(300):
            grade = 4 + s % 6
            theta = -1.4 + 0.5 * (grade - 4) + rng.gauss(0, 0.7)
            order = sorted(items, key=lambda x: x[2])
            for item, skill, d in order[:70]:
                p = 1 / (1 + math.exp(-(theta - d)))
                w.writerow([f"s{s:03d}", item, skill, int(rng.random() < p), grade, t])
                t += 1
                theta += 0.01


def pulls(rng: random.Random, pack, path: str) -> None:
    start = datetime(2026, 12, 1, 9, 0, 0)
    outs = pack.outcomes
    weights = [o.p * (0.5 if o.tier == "chase" else 1.0) for o in outs]
    rows = []
    for u in range(2000):
        user = f"p{u:03d}"
        n = rng.randint(2, 18)
        if u in (7, 19):
            n = 0
            t = start + timedelta(days=3, hours=u)
            for _ in range(14):          # 14 packs in an evening: 350 spent
                rows.append((user, t, rng.choices(outs, weights)[0]))
                t += timedelta(minutes=9)
        if u == 42:
            n = 0
            t = start + timedelta(days=5, hours=20)
            commons = [o for o in outs if o.tier == "common"]
            for _ in range(12):          # 12 packs in 11 minutes, mostly commons
                rows.append((user, t, rng.choice(commons)))
                t += timedelta(minutes=1)
        for _ in range(n):
            t = start + timedelta(seconds=rng.randrange(14 * 86400))
            rows.append((user, t, rng.choices(outs, weights)[0]))
    rows.sort(key=lambda r: r[1])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user", "time", "pack", "price", "card", "value"])
        for user, t, o in rows:
            w.writerow([user, t.isoformat(), pack.name, pack.price, o.name, o.value])


def rolls(rng: random.Random, pack, path: str) -> None:
    with open(path, "w") as f:
        for nonce in range(50):
            seed = f"{rng.getrandbits(128):032x}"
            client = f"player-{nonce % 5}"
            result = outcome_for(pack, roll(seed, client, nonce)).name
            if nonce == 31:
                result = "Common A" if result != "Common A" else "Common B"
            f.write(json.dumps({"server_seed_hash": commit(seed), "server_seed": seed,
                                "client_seed": client, "nonce": nonce, "result": result}) + "\n")


def main(out: str = os.path.join(HERE, "data")) -> str:
    os.makedirs(out, exist_ok=True)
    rng = random.Random(11)
    pack = load_pack(os.path.join(HERE, "pack.json"))
    attempts(rng, os.path.join(out, "attempts.csv"))
    pulls(rng, pack, os.path.join(out, "pulls.csv"))
    rolls(rng, pack, os.path.join(out, "rolls.jsonl"))
    return out


if __name__ == "__main__":
    print("wrote", main(*sys.argv[1:]))
