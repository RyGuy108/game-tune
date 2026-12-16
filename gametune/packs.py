"""Digital card packs: expected value, odds, repricing, fairness and limits.

A pack is a price and a list of outcomes (cards or tiers), each with a market
value and either a probability or a weight. Everything here is plain
arithmetic on that table, so a player, a regulator or the company itself can
check the same numbers.
"""
from __future__ import annotations

import bisect
import csv
import hashlib
import hmac
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from .stats import binom_two_sided_p, chi2_cdf


@dataclass
class Outcome:
    name: str
    value: float
    p: float
    tier: str = ""
    stock: Optional[int] = None


@dataclass
class Fees:
    sellback: float = 0.05        # share kept when a card is sold back
    withdrawal: float = 0.03      # share kept when cash leaves the site
    shipping: float = 5.0         # per shipment
    cards_per_shipment: int = 1


@dataclass
class Pack:
    name: str
    price: float
    outcomes: list[Outcome]
    fees: Fees = field(default_factory=Fees)
    claimed_rtp: Optional[float] = None    # what the site says, e.g. 1.0 for "100% expected return"

    def normalized(self) -> "Pack":
        total = sum(o.p for o in self.outcomes)
        if total <= 0:
            raise ValueError("pack has no odds")
        outs = [Outcome(o.name, o.value, o.p / total, o.tier, o.stock) for o in self.outcomes]
        return Pack(self.name, self.price, outs, self.fees, self.claimed_rtp)


def load_pack(path: str) -> Pack:
    with open(path) as f:
        raw = json.load(f)
    return pack_from_dict(raw)


def pack_from_dict(raw: dict) -> Pack:
    fees = Fees(**raw.get("fees", {}))
    outs = []
    for o in raw["outcomes"]:
        if "odds" in o and isinstance(o["odds"], str) and o["odds"].lower().startswith("1 in"):
            p = 1.0 / float(o["odds"][4:].replace(",", ""))
        else:
            p = float(o.get("p", o.get("weight", 0)))
        outs.append(Outcome(o["name"], float(o["value"]), p, o.get("tier", ""), o.get("stock")))
    pack = Pack(raw.get("name", "pack"), float(raw["price"]), outs, fees, raw.get("claimed_rtp"))
    return pack.normalized()


@dataclass
class Summary:
    pack: str
    price: float
    ev: float                  # market value of an average pull
    rtp: float                 # ev / price
    rtp_sold_back: float       # if every card is sold back to the site, then cashed out
    rtp_shipped: float         # if every card is shipped home
    p_at_least_price: float    # chance one pull is worth the price or more
    median_value: float
    house_edge_sold_back: float
    claim_ok: Optional[bool]
    tiers: list[dict]


def summarize(pack: Pack) -> Summary:
    pk = pack.normalized()
    f = pk.fees
    ev = sum(o.p * o.value for o in pk.outcomes)
    sold = sum(o.p * o.value * (1 - f.sellback) for o in pk.outcomes) * (1 - f.withdrawal)
    ship_cost = f.shipping / max(1, f.cards_per_shipment)
    shipped = sum(o.p * max(0.0, o.value - ship_cost) for o in pk.outcomes)
    p_win = sum(o.p for o in pk.outcomes if o.value >= pk.price)
    by_value = sorted(pk.outcomes, key=lambda o: o.value)
    acc, med = 0.0, by_value[-1].value
    for o in by_value:
        acc += o.p
        if acc >= 0.5:
            med = o.value
            break
    tiers: dict[str, list[Outcome]] = defaultdict(list)
    for o in pk.outcomes:
        tiers[o.tier or o.name].append(o)
    tier_rows = []
    for t, os_ in tiers.items():
        p = sum(o.p for o in os_)
        tier_rows.append({"tier": t, "p": p, "one_in": 1 / p if p else math.inf,
                          "avg_value": sum(o.p * o.value for o in os_) / p if p else 0.0,
                          "ev_share": sum(o.p * o.value for o in os_) / ev if ev else 0.0})
    tier_rows.sort(key=lambda r: -r["avg_value"])
    claim = None if pk.claimed_rtp is None else ev / pk.price >= pk.claimed_rtp - 1e-9
    return Summary(pk.name, pk.price, ev, ev / pk.price, sold / pk.price, shipped / pk.price,
                   p_win, med, 1 - sold / pk.price, claim, tier_rows)


def reprice(pack: Pack, prices: dict[str, float]) -> Pack:
    """The same pack with today's market values."""
    outs = [Outcome(o.name, float(prices.get(o.name, o.value)), o.p, o.tier, o.stock) for o in pack.outcomes]
    return Pack(pack.name, pack.price, outs, pack.fees, pack.claimed_rtp)


def retune(pack: Pack, target_rtp: float, max_ratio: float = 3.0) -> tuple[Pack, float]:
    """Move odds so the pack returns `target_rtp` again after prices change.

    Uses the smallest change in the information sense: new odds are the old
    odds times exp(lambda * value), normalized (an exponential tilt). Every
    card stays possible and cards keep their order of likelihood within a
    value. Refuses if any card's odds would move by more than `max_ratio`.
    """
    pk = pack.normalized()
    vals = [o.value for o in pk.outcomes]
    target = target_rtp * pk.price
    if not min(vals) < target < max(vals):
        raise ValueError(f"no odds can give {target_rtp:.0%}: values range "
                         f"{min(vals):.2f} to {max(vals):.2f} for a {pk.price:.2f} pack")
    scale = max(vals) - min(vals)

    def mean(lam: float) -> tuple[float, list[float]]:
        z = [o.p * math.exp(lam * (o.value - vals[0]) / scale) for o in pk.outcomes]
        tot = sum(z)
        ws = [x / tot for x in z]
        return sum(w * v for w, v in zip(ws, vals)), ws

    lo, hi = -50.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        m, _ = mean(mid)
        if m < target:
            lo = mid
        else:
            hi = mid
    lam = (lo + hi) / 2
    _, ws = mean(lam)
    worst = max(max(w / o.p, o.p / w) for w, o in zip(ws, pk.outcomes) if o.p > 0)
    if worst > max_ratio:
        raise ValueError(f"hitting {target_rtp:.0%} would change some odds {worst:.1f}x; "
                         f"reprice the pack or allow more with --max-ratio")
    outs = [Outcome(o.name, o.value, w, o.tier, o.stock) for o, w in zip(pk.outcomes, ws)]
    return Pack(pk.name, pk.price, outs, pk.fees, pk.claimed_rtp), lam / scale


def inventory_rtp(pack: Pack) -> Optional[float]:
    """If pulls come from a real stock of cards, the odds are the stock counts."""
    if any(o.stock is None for o in pack.outcomes):
        return None
    total = sum(o.stock for o in pack.outcomes)
    if total == 0:
        return 0.0
    return sum(o.stock * o.value for o in pack.outcomes) / total / pack.price


def depletion(pack: Pack, pulls: int, seed: int = 0, runs: int = 2000) -> dict:
    """How far the return can drift as stock is pulled without restocking.

    Simulates `pulls` draws without replacement and reports the spread of the
    return on the stock that is left.
    """
    import random
    if any(o.stock is None for o in pack.outcomes):
        raise ValueError("every outcome needs a stock count")
    rng = random.Random(seed)
    base = inventory_rtp(pack)
    results = []
    counts0 = [o.stock for o in pack.outcomes]
    for _ in range(runs):
        counts = list(counts0)
        total = sum(counts)
        for _ in range(min(pulls, total - 1)):
            r = rng.randrange(total)
            acc = 0
            for i, c in enumerate(counts):
                acc += c
                if r < acc:
                    counts[i] -= 1
                    break
            total -= 1
        results.append(sum(c * o.value for c, o in zip(counts, pack.outcomes)) / total / pack.price)
    results.sort()
    q = lambda x: results[min(len(results) - 1, int(x * len(results)))]
    return {"start": base, "pulls": pulls, "p05": q(0.05), "median": q(0.5), "p95": q(0.95),
            "share_below_start_minus_5pts": sum(r < base - 0.05 for r in results) / len(results)}


@dataclass
class Audit:
    pulls: int
    chi2: float
    df: int
    p_value: float
    rows: list[dict]
    verdict: str


def audit(pack: Pack, pulled: list[str], by_tier: bool = True, alpha: float = 0.01) -> Audit:
    """Do logged pulls match the published odds?

    Pearson chi-square on tiers (bins with fewer than 5 expected pulls are
    pooled), plus an exact binomial test for each tier so a rare tier that
    comes up too seldom shows even when the overall test can't see it.
    """
    pk = pack.normalized()
    key = (lambda o: o.tier or o.name) if by_tier else (lambda o: o.name)
    names = {o.name: key(o) for o in pk.outcomes}
    probs: dict[str, float] = defaultdict(float)
    for o in pk.outcomes:
        probs[key(o)] += o.p
    counts: dict[str, int] = defaultdict(int)
    unknown = 0
    for n in pulled:
        k = names.get(n, n if n in probs else None)
        if k is None:
            unknown += 1
        else:
            counts[k] += 1
    n = sum(counts.values())
    rows = []
    for k, p in sorted(probs.items(), key=lambda kv: kv[1]):
        exp = n * p
        rows.append({"tier": k, "published": p, "observed": counts[k] / n if n else 0.0,
                     "count": counts[k], "expected": exp,
                     "p_value": binom_two_sided_p(counts[k], n, p) if n else 1.0})
    # pool small bins, rarest first
    bins, cur_o, cur_e = [], 0, 0.0
    for r in rows:
        cur_o += r["count"]
        cur_e += r["expected"]
        if cur_e >= 5:
            bins.append((cur_o, cur_e))
            cur_o, cur_e = 0, 0.0
    if cur_e > 0:
        if bins:
            o, e = bins.pop()
            bins.append((o + cur_o, e + cur_e))
        else:
            bins.append((cur_o, cur_e))
    chi2 = sum((o - e) ** 2 / e for o, e in bins if e > 0)
    df = max(1, len(bins) - 1)
    p_value = 1 - chi2_cdf(chi2, df) if len(bins) > 1 else 1.0
    worst = min((r["p_value"] for r in rows), default=1.0)
    m = len(rows) or 1
    if unknown:
        verdict = f"{unknown} pulls are not in the published table"
    elif p_value < alpha or worst * m < alpha:
        bad = [r["tier"] for r in rows if r["p_value"] * m < alpha]
        verdict = "pulls do not match the published odds" + (f" ({', '.join(bad)})" if bad else "")
    else:
        verdict = "pulls are consistent with the published odds"
    return Audit(n, chi2, df, p_value, rows, verdict)


# ---- provably fair rolls -------------------------------------------------

def commit(server_seed: str) -> str:
    return hashlib.sha256(server_seed.encode()).hexdigest()


def roll(server_seed: str, client_seed: str, nonce: int) -> float:
    """A number in [0, 1) that neither side can choose alone."""
    digest = hmac.new(server_seed.encode(), f"{client_seed}:{nonce}".encode(), hashlib.sha256).hexdigest()
    return int(digest[:13], 16) / float(16 ** 13)


def outcome_for(pack: Pack, r: float) -> Outcome:
    pk = pack.normalized()
    cum, acc = [], 0.0
    for o in pk.outcomes:
        acc += o.p
        cum.append(acc)
    i = bisect.bisect_right(cum, r * acc)
    return pk.outcomes[min(i, len(pk.outcomes) - 1)]


def verify(pack: Pack, records: list[dict]) -> list[dict]:
    """Check revealed seeds against their commitments and the card awarded.

    Each record: server_seed_hash, server_seed (revealed later), client_seed,
    nonce, result (card name). Returns the records that fail.
    """
    bad = []
    for rec in records:
        problems = []
        seed = rec.get("server_seed")
        if not seed:
            problems.append("server seed not revealed")
        else:
            if commit(seed) != rec.get("server_seed_hash"):
                problems.append("revealed seed does not match its commitment")
            expect = outcome_for(pack, roll(seed, rec["client_seed"], int(rec["nonce"]))).name
            if expect != rec.get("result"):
                problems.append(f"roll gives {expect}, site awarded {rec.get('result')}")
        if problems:
            bad.append({**rec, "problems": problems})
    return bad


# ---- spending limits -----------------------------------------------------

@dataclass
class Limits:
    day: float = 200.0             # spend in any 24 hours
    week: float = 500.0
    chase_pulls: int = 10          # this many pulls in a row ...
    chase_minutes: float = 15.0    # ... within this many minutes ...
    chase_loss: float = 100.0      # ... while down this much
    personal: dict = field(default_factory=dict)   # user -> their own daily limit


def load_pulls(path: str) -> list[dict]:
    """CSV with user, time (ISO 8601), pack, price, value and optionally card."""
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out.append({"user": row["user"], "time": datetime.fromisoformat(row["time"]),
                        "pack": row.get("pack", ""), "price": float(row["price"]),
                        "value": float(row.get("value") or 0), "card": row.get("card", "")})
    return sorted(out, key=lambda r: r["time"])


def spending_flags(pulls: list[dict], limits: Optional[Limits] = None) -> list[dict]:
    """Moments a player went over a spending limit or kept buying while losing fast."""
    lim = limits or Limits()
    by_user: dict[str, list[dict]] = defaultdict(list)
    for p in pulls:
        by_user[p["user"]].append(p)
    flags = []
    for user, ps in by_user.items():
        day_cap = lim.personal.get(user, lim.day)
        flagged = set()
        for i, p in enumerate(ps):
            for label, window, cap in (("day", timedelta(days=1), day_cap), ("week", timedelta(days=7), lim.week)):
                spent = sum(q["price"] for q in ps[:i + 1] if p["time"] - q["time"] < window)
                if spent > cap and label not in flagged:
                    flagged.add(label)
                    flags.append({"user": user, "time": p["time"].isoformat(), "kind": f"over {label} limit",
                                  "detail": f"spent {spent:.2f} in a {label}, limit {cap:.2f}"})
            j = i - lim.chase_pulls + 1
            if j >= 0 and "chase" not in flagged:
                run = ps[j:i + 1]
                minutes = (run[-1]["time"] - run[0]["time"]).total_seconds() / 60
                net = sum(q["value"] - q["price"] for q in run)
                if minutes <= lim.chase_minutes and -net >= lim.chase_loss:
                    flagged.add("chase")
                    flags.append({"user": user, "time": p["time"].isoformat(), "kind": "fast losing streak",
                                  "detail": f"{len(run)} pulls in {minutes:.0f} min, down {-net:.2f}"})
    return sorted(flags, key=lambda f: f["time"])
