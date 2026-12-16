"""Command line: game-tune learn ... | game-tune packs ..."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from typing import Optional

from . import __version__
from .elo import EloConfig, Model, item_report, load_attempts, simulate, zone_report
from .packs import (Limits, audit, depletion, inventory_rtp, load_pack, load_pulls, reprice,
                    retune, spending_flags, summarize, verify)


def _pct(x: float) -> str:
    return f"{x:.1%}"


def _odds(n: float) -> str:
    return "1 in " + (format(n, ".1f") if n < 10 else format(n, ",.0f"))


def _out(text: str, path: Optional[str]) -> None:
    if path:
        with open(path, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


def cmd_learn(a: argparse.Namespace) -> int:
    cfg = EloConfig(target=a.target)
    if a.action == "simulate":
        rows = [simulate(policy=p, learners=a.learners, answers=a.answers, seed=a.seed, cfg=cfg)
                for p in ("fixed", "adaptive")]
        if a.json:
            _out(json.dumps([asdict(r) for r in rows], indent=2) + "\n", a.out)
            return 0
        lines = [f"{'order':<10}{'answers':>9}{'right':>8}{'in 60-90% range':>17}{'difficulty recovered':>22}{'mastered':>10}"]
        for r in rows:
            lines.append(f"{r.policy:<10}{r.answers:>9}{_pct(r.right_rate):>8}{_pct(r.in_zone):>17}"
                         f"{r.difficulty_corr:>22.2f}{_pct(r.mastered_share):>10}")
        _out("\n".join(lines) + "\n", a.out)
        return 0
    attempts = load_attempts(a.attempts)
    if not attempts:
        print("no answers in that file", file=sys.stderr)
        return 1
    m = Model(cfg).fit(attempts)
    flags = item_report(m, min_answers=a.min_answers)
    zones = zone_report(attempts, cfg)
    if a.json:
        _out(json.dumps({"answers": m.answers, "log_loss": m.log_loss / m.answers,
                         "items": [asdict(f) for f in flags], "by_grade": [asdict(z) for z in zones]},
                        indent=2) + "\n", a.out)
        return 0
    lines = [f"{m.answers} answers, {len(m.seen)} questions, {len({x.learner for x in attempts})} learners. "
             f"Prediction log loss {m.log_loss / m.answers:.3f} (0.693 is a coin flip).", "",
             "By grade (replayed in time order):",
             f"  {'grade':<8}{'answers':>9}{'right':>8}{'in 60-90%':>11}{'over 90%':>10}"]
    for z in zones:
        lines.append(f"  {z.group:<8}{z.answers:>9}{_pct(z.right_rate):>8}{_pct(z.in_zone):>11}{_pct(z.too_easy):>10}")
    flagged = [f for f in flags if f.flag != "ok"]
    lines += ["", f"Questions to look at ({len(flagged)} of {len(flags)} with {a.min_answers}+ answers):"]
    for f in flagged[:a.top]:
        lines.append(f"  {f.flag:<9}{f.item:<10}{f.skill:<14}{_pct(f.right_rate):>7} right of {f.answers:<5}"
                     f"(range {_pct(f.low)} to {_pct(f.high)})")
    _out("\n".join(lines) + "\n", a.out)
    return 0


def _summary_text(s, title: str = "") -> list[str]:
    claim = "" if s.claim_ok is None else ("  matches the claim" if s.claim_ok else "  BELOW the claimed return")
    lines = [title or f"{s.pack} at {s.price:.2f}",
             f"  average pull worth {s.ev:.2f}: {_pct(s.rtp)} of the price{claim}",
             f"  sold back and cashed out: {_pct(s.rtp_sold_back)} (site keeps {_pct(s.house_edge_sold_back)})",
             f"  shipped home: {_pct(s.rtp_shipped)}",
             f"  chance a pull is worth the price or more: {_pct(s.p_at_least_price)}; typical pull {s.median_value:.2f}",
             f"  {'tier':<10}{'odds':>12}{'avg value':>11}{'share of value':>16}"]
    for t in s.tiers:
        lines.append(f"  {t['tier']:<10}{_odds(t['one_in']):>12}{t['avg_value']:>11.2f}"
                     f"{_pct(t['ev_share']):>16}")
    return lines


def cmd_packs(a: argparse.Namespace) -> int:
    pack = load_pack(a.pack)
    if a.action == "ev":
        s = summarize(pack)
        if a.json:
            _out(json.dumps(asdict(s), indent=2) + "\n", a.out)
        else:
            lines = _summary_text(s)
            inv = inventory_rtp(pack)
            if inv is not None:
                lines.append(f"  return on current stock: {_pct(inv)}")
            _out("\n".join(lines) + "\n", a.out)
        return 0
    if a.action == "retune":
        with open(a.prices) as f:
            prices = json.load(f)
        now = reprice(pack, prices)
        before = summarize(now)
        target = a.target if a.target is not None else (pack.claimed_rtp or summarize(pack).rtp)
        lines = _summary_text(before, f"{pack.name} at today's prices")
        try:
            new, lam = retune(now, target, a.max_ratio)
        except ValueError as e:
            lines += ["", f"Can't retune: {e}"]
            _out("\n".join(lines) + "\n", a.out)
            return 1
        lines += ["", f"New odds for {_pct(target)}:",
                  f"  {'card':<12}{'value':>9}{'old odds':>14}{'new odds':>14}{'change':>9}"]
        for o, n in zip(now.outcomes, new.outcomes):
            lines.append(f"  {o.name:<12}{o.value:>9.2f}{'1 in ' + format(1 / o.p, ',.1f'):>14}"
                         f"{'1 in ' + format(1 / n.p, ',.1f'):>14}{n.p / o.p - 1:>+9.1%}")
        lines += ["", *_summary_text(summarize(new), "After retuning")[1:5]]
        if a.write:
            raw = {"name": new.name, "price": new.price, "claimed_rtp": new.claimed_rtp,
                   "fees": asdict(new.fees),
                   "outcomes": [{k: v for k, v in asdict(o).items() if v not in (None, "")} for o in new.outcomes]}
            with open(a.write, "w") as f:
                json.dump(raw, f, indent=2)
            lines.append(f"\nWrote {a.write}")
        _out("\n".join(lines) + "\n", a.out)
        return 0
    if a.action == "audit":
        pulled = [r["card"] for r in load_pulls(a.pulls) if r.get("card")]
        res = audit(pack, pulled, by_tier=not a.by_card)
        if a.json:
            _out(json.dumps(asdict(res), indent=2) + "\n", a.out)
            return 0
        lines = [f"{res.pulls} pulls: {res.verdict}.",
                 f"chi-square {res.chi2:.1f} on {res.df} degrees of freedom, p = {res.p_value:.3g}", "",
                 f"{'tier':<10}{'published':>11}{'observed':>10}{'count':>7}{'expected':>10}{'p':>9}"]
        for r in res.rows:
            lines.append(f"{r['tier']:<10}{r['published']:>11.2%}{r['observed']:>10.2%}{r['count']:>7}"
                         f"{r['expected']:>10.1f}{r['p_value']:>9.3g}")
        _out("\n".join(lines) + "\n", a.out)
        return 0 if "consistent" in res.verdict else 2
    if a.action == "verify":
        with open(a.rolls) as f:
            recs = [json.loads(line) for line in f if line.strip()]
        bad = verify(pack, recs)
        lines = [f"{len(recs)} rolls checked, {len(bad)} failed."]
        for b in bad:
            lines.append(f"  nonce {b.get('nonce')}: {'; '.join(b['problems'])}")
        _out("\n".join(lines) + "\n", a.out)
        return 2 if bad else 0
    if a.action == "stock":
        d = depletion(pack, a.pulls, seed=a.seed)
        _out(f"Return on stock now {_pct(d['start'])}. After {d['pulls']} pulls with no restock: "
             f"median {_pct(d['median'])}, 90% of the time between {_pct(d['p05'])} and {_pct(d['p95'])}; "
             f"{_pct(d['share_below_start_minus_5pts'])} chance it falls 5 points or more.\n", a.out)
        return 0
    raise AssertionError(a.action)


def cmd_limits(a: argparse.Namespace) -> int:
    lim = Limits(day=a.day, week=a.week, chase_pulls=a.chase_pulls, chase_minutes=a.chase_minutes,
                 chase_loss=a.chase_loss)
    flags = spending_flags(load_pulls(a.pulls), lim)
    if a.json:
        _out(json.dumps(flags, indent=2) + "\n", a.out)
    else:
        lines = [f"{len(flags)} flags for {len({f['user'] for f in flags})} players."]
        for f in flags:
            lines.append(f"  {f['time']}  {f['user']:<10}{f['kind']:<20}{f['detail']}")
        _out("\n".join(lines) + "\n", a.out)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="game-tune", description=__doc__)
    p.add_argument("--version", action="version", version=f"game-tune {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    learn = sub.add_parser("learn", help="question difficulty for a learning game")
    lsub = learn.add_subparsers(dest="action", required=True)
    fit = lsub.add_parser("fit", help="estimate difficulty from an answer log and flag questions")
    fit.add_argument("attempts", help="CSV: learner, item, skill, correct, grade, t")
    fit.add_argument("--min-answers", type=int, default=30)
    fit.add_argument("--top", type=int, default=15)
    sim = lsub.add_parser("simulate", help="compare a fixed question order with adaptive picking")
    sim.add_argument("--learners", type=int, default=200)
    sim.add_argument("--answers", type=int, default=60)
    sim.add_argument("--seed", type=int, default=1)
    for sp in (fit, sim):
        sp.add_argument("--target", type=float, default=0.75)
        sp.add_argument("--json", action="store_true")
        sp.add_argument("--out")

    packs = sub.add_parser("packs", help="pack odds, value and fairness")
    psub = packs.add_subparsers(dest="action", required=True)
    def pack_cmd(name: str, help_: str) -> argparse.ArgumentParser:
        sp = psub.add_parser(name, help=help_)
        sp.add_argument("pack", help="pack JSON")
        sp.add_argument("--json", action="store_true")
        sp.add_argument("--out")
        return sp

    pack_cmd("ev", "expected value after fees and the odds of each tier")
    rt = pack_cmd("retune", "new odds that keep the return after prices move")
    rt.add_argument("--prices", required=True, help="JSON of card name to today's value")
    rt.add_argument("--target", type=float, help="return to aim for, e.g. 1.0 (default: the claim)")
    rt.add_argument("--max-ratio", type=float, default=3.0)
    rt.add_argument("--write", help="save the retuned pack here")
    au = pack_cmd("audit", "check a pull log against the published odds")
    au.add_argument("pulls", help="CSV with a card column")
    au.add_argument("--by-card", action="store_true")
    ve = pack_cmd("verify", "check provably fair roll records")
    ve.add_argument("rolls", help="JSONL: server_seed_hash, server_seed, client_seed, nonce, result")
    st = pack_cmd("stock", "how the return drifts as real stock runs down")
    st.add_argument("--pulls", type=int, default=200)
    st.add_argument("--seed", type=int, default=0)

    li = sub.add_parser("limits", help="flag spending over limits and fast losing streaks")
    li.add_argument("pulls", help="CSV: user, time, price, value")
    li.add_argument("--day", type=float, default=200.0)
    li.add_argument("--week", type=float, default=500.0)
    li.add_argument("--chase-pulls", type=int, default=10)
    li.add_argument("--chase-minutes", type=float, default=15.0)
    li.add_argument("--chase-loss", type=float, default=100.0)
    li.add_argument("--json", action="store_true")
    li.add_argument("--out")

    a = p.parse_args(argv)
    return {"learn": cmd_learn, "packs": cmd_packs, "limits": cmd_limits}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
