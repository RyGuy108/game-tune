"""Adaptive difficulty for practice questions, using the Elo method from
adaptive learning systems (Pelanek 2016, Computers & Education).

Each learner has a skill estimate per topic and each question a difficulty.
The chance a learner gets a question right is logistic(skill - difficulty).
After every answer both move toward what happened, by a step that starts
large and shrinks as evidence builds up: U(n) = a / (1 + b n).
"""
from __future__ import annotations

import csv
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Optional

from .stats import correlation, logistic, logit, median, wilson_interval


@dataclass
class EloConfig:
    a: float = 1.0                 # first step size
    b: float = 0.05                # how fast the step shrinks
    target: float = 0.75           # success rate to aim questions at
    mastery: float = 0.90          # chance on a typical question that counts as mastered
    mastery_min_answers: int = 10
    recent: int = 20               # questions not repeated within this many answers


@dataclass
class Attempt:
    learner: str
    item: str
    skill: str
    correct: bool
    grade: str = ""
    t: float = 0.0


@dataclass
class Model:
    cfg: EloConfig = field(default_factory=EloConfig)
    ability: dict = field(default_factory=lambda: defaultdict(float))       # (learner, skill)
    ability_n: dict = field(default_factory=lambda: defaultdict(int))
    difficulty: dict = field(default_factory=lambda: defaultdict(float))    # item
    difficulty_n: dict = field(default_factory=lambda: defaultdict(int))
    item_skill: dict = field(default_factory=dict)
    item_grade: dict = field(default_factory=dict)
    learner_grade: dict = field(default_factory=dict)
    history: dict = field(default_factory=lambda: defaultdict(list))        # learner -> recent items
    seen: dict = field(default_factory=lambda: defaultdict(lambda: [0, 0])) # item -> [right, total]
    log_loss: float = 0.0
    answers: int = 0

    def step(self, n: int) -> float:
        return self.cfg.a / (1.0 + self.cfg.b * n)

    def predict(self, learner: str, item: str) -> float:
        skill = self.item_skill.get(item, "")
        return logistic(self.ability[(learner, skill)] - self.difficulty[item])

    def update(self, at: Attempt) -> float:
        """Record one answer; returns the prediction made before seeing it."""
        self.item_skill.setdefault(at.item, at.skill)
        if at.grade:
            self.learner_grade[at.learner] = at.grade
        key = (at.learner, at.skill)
        p = logistic(self.ability[key] - self.difficulty[at.item])
        err = (1.0 if at.correct else 0.0) - p
        self.ability[key] += self.step(self.ability_n[key]) * err
        self.difficulty[at.item] -= self.step(self.difficulty_n[at.item]) * err
        self.ability_n[key] += 1
        self.difficulty_n[at.item] += 1
        h = self.history[at.learner]
        h.append(at.item)
        del h[:-self.cfg.recent]
        s = self.seen[at.item]
        s[0] += int(at.correct)
        s[1] += 1
        q = min(max(p, 1e-9), 1 - 1e-9)
        self.log_loss += -(1 if at.correct else 0) * math.log(q) - (0 if at.correct else 1) * math.log(1 - q)
        self.answers += 1
        return p

    def fit(self, attempts: Iterable[Attempt]) -> "Model":
        for at in sorted(attempts, key=lambda x: x.t):
            self.update(at)
        return self

    def choose(self, learner: str, skill: str, items: Optional[list[str]] = None,
               target: Optional[float] = None) -> Optional[str]:
        """The unseen question whose predicted success is closest to the target."""
        target = self.cfg.target if target is None else target
        pool = items if items is not None else [i for i, s in self.item_skill.items() if s == skill]
        recent = set(self.history[learner])
        fresh = [i for i in pool if i not in recent] or list(pool)
        if not fresh:
            return None
        want = self.ability[(learner, skill)] - logit(target)    # difficulty that gives the target
        return min(fresh, key=lambda i: (abs(self.difficulty[i] - want), i))

    def mastered(self, learner: str, skill: str) -> bool:
        items = [self.difficulty[i] for i, s in self.item_skill.items() if s == skill]
        if not items or self.ability_n[(learner, skill)] < self.cfg.mastery_min_answers:
            return False
        return logistic(self.ability[(learner, skill)] - median(items)) >= self.cfg.mastery


@dataclass
class ItemFlag:
    item: str
    skill: str
    answers: int
    right_rate: float
    low: float
    high: float
    difficulty: float
    flag: str          # too easy | too hard | ok


def item_report(model: Model, min_answers: int = 30, easy: float = 0.95, hard: float = 0.35) -> list[ItemFlag]:
    """Questions that almost everyone gets right (or wrong), with a confidence range."""
    out = []
    for item, (right, total) in model.seen.items():
        if total < min_answers:
            continue
        lo, hi = wilson_interval(right, total)
        flag = "too easy" if lo >= easy - 0.05 and right / total >= easy else \
            "too hard" if hi <= hard + 0.05 and right / total <= hard else "ok"
        out.append(ItemFlag(item, model.item_skill.get(item, ""), total, right / total, lo, hi,
                            model.difficulty[item], flag))
    return sorted(out, key=lambda f: (f.flag == "ok", -f.right_rate))


@dataclass
class ZoneReport:
    group: str
    answers: int
    right_rate: float
    in_zone: float         # share of answers predicted between 60% and 90%
    too_easy: float        # share predicted above 90%


def zone_report(attempts: list[Attempt], cfg: Optional[EloConfig] = None, by: str = "grade") -> list[ZoneReport]:
    """How often learners got questions in the useful range, replaying the log in time order."""
    m = Model(cfg or EloConfig())
    rows: dict[str, list[tuple[bool, float]]] = defaultdict(list)
    for at in sorted(attempts, key=lambda x: x.t):
        seen_before = m.ability_n[(at.learner, at.skill)] >= 5 and m.difficulty_n[at.item] >= 5
        p = m.update(at)
        if seen_before:
            rows[getattr(at, by) or "all"].append((at.correct, p))
    out = []
    for g, xs in sorted(rows.items()):
        n = len(xs)
        out.append(ZoneReport(g, n, sum(c for c, _ in xs) / n,
                              sum(1 for _, p in xs if 0.6 <= p <= 0.9) / n,
                              sum(1 for _, p in xs if p > 0.9) / n))
    return out


def load_attempts(path: str) -> list[Attempt]:
    out = []
    with open(path, newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            c = str(row.get("correct", "")).strip().lower()
            out.append(Attempt(learner=row["learner"], item=row["item"], skill=row.get("skill", ""),
                               correct=c in ("1", "true", "yes", "y", "t"),
                               grade=row.get("grade", ""), t=float(row.get("t") or i)))
    return out


@dataclass
class SimResult:
    policy: str
    answers: int
    right_rate: float
    in_zone: float
    difficulty_corr: float     # how well the model recovered true difficulty
    mastered_share: float


def simulate(learners: int = 200, items: int = 120, answers: int = 60, seed: int = 1,
             policy: str = "adaptive", learn_rate: float = 0.02, cfg: Optional[EloConfig] = None) -> SimResult:
    """Simulated learners whose true skill rises a little with each answer.

    policy "adaptive" picks with Model.choose; "fixed" serves questions in a set
    order of increasing difficulty, the way a static level sequence does.
    """
    rng = random.Random(seed)
    cfg = cfg or EloConfig()
    true_d = {f"q{i:03d}": rng.gauss(0, 1.2) for i in range(items)}
    order = sorted(true_d, key=true_d.get)
    m = Model(cfg)
    for q in true_d:
        m.item_skill[q] = "math"
    total = right = zone = 0
    t = 0.0
    for s in range(learners):
        name = f"s{s:03d}"
        theta = rng.gauss(0.5, 1.0)
        for k in range(answers):
            if policy == "adaptive":
                q = m.choose(name, "math") or order[0]
            else:
                q = order[min(len(order) - 1, k * len(order) // answers)]
            p_true = logistic(theta - true_d[q])
            ok = rng.random() < p_true
            m.update(Attempt(name, q, "math", ok, t=t))
            t += 1
            total += 1
            right += ok
            zone += 0.6 <= p_true <= 0.9
            theta += learn_rate
    mastered = sum(m.mastered(f"s{s:03d}", "math") for s in range(learners)) / learners
    ids = list(true_d)
    corr = correlation([true_d[i] for i in ids], [m.difficulty[i] for i in ids])
    return SimResult(policy, total, right / total, zone / total, corr, mastered)
