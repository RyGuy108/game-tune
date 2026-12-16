import math
import unittest
from datetime import datetime, timedelta

from gametune.packs import (Limits, audit, commit, depletion, inventory_rtp, outcome_for, pack_from_dict,
                            reprice, retune, roll, spending_flags, summarize, verify)

RAW = {"name": "test", "price": 10, "claimed_rtp": 1.0,
       "fees": {"sellback": 0.05, "withdrawal": 0.03, "shipping": 5, "cards_per_shipment": 1},
       "outcomes": [{"name": "c", "tier": "common", "value": 5, "p": 0.8},
                    {"name": "r", "tier": "rare", "value": 20, "p": 0.15},
                    {"name": "x", "tier": "chase", "value": 80, "odds": "1 in 20"}]}


def pack():
    return pack_from_dict(RAW)


class PackTest(unittest.TestCase):
    def test_odds_are_normalized(self):
        pk = pack()
        self.assertAlmostEqual(sum(o.p for o in pk.outcomes), 1.0)
        self.assertAlmostEqual(pk.outcomes[2].p, 0.05)

    def test_summary_by_hand(self):
        s = summarize(pack())
        self.assertAlmostEqual(s.ev, 0.8 * 5 + 0.15 * 20 + 0.05 * 80)     # 11
        self.assertAlmostEqual(s.rtp, 1.1)
        self.assertAlmostEqual(s.rtp_sold_back, 1.1 * 0.95 * 0.97)
        self.assertAlmostEqual(s.rtp_shipped, (0.8 * 0 + 0.15 * 15 + 0.05 * 75) / 10)
        self.assertAlmostEqual(s.p_at_least_price, 0.2)
        self.assertEqual(s.median_value, 5)
        self.assertTrue(s.claim_ok)
        chase = [t for t in s.tiers if t["tier"] == "chase"][0]
        self.assertAlmostEqual(chase["one_in"], 20)
        self.assertAlmostEqual(sum(t["ev_share"] for t in s.tiers), 1.0)

    def test_price_drop_breaks_the_claim(self):
        s = summarize(reprice(pack(), {"x": 40}))
        self.assertAlmostEqual(s.rtp, 0.9)
        self.assertFalse(s.claim_ok)

    def test_retune_restores_target_with_small_changes(self):
        now = reprice(pack(), {"x": 40})
        new, lam = retune(now, 1.0)
        self.assertAlmostEqual(summarize(new).rtp, 1.0, places=6)
        self.assertGreater(lam, 0)
        self.assertAlmostEqual(sum(o.p for o in new.outcomes), 1.0)
        # exponential tilt: log odds ratio is linear in value
        r = [math.log(n.p / o.p) for n, o in zip(new.outcomes, now.normalized().outcomes)]
        v = [o.value for o in now.outcomes]
        self.assertAlmostEqual((r[1] - r[0]) / (v[1] - v[0]), (r[2] - r[0]) / (v[2] - v[0]), places=6)

    def test_retune_refuses_impossible_or_large_moves(self):
        with self.assertRaises(ValueError):
            retune(pack(), 9.0)
        with self.assertRaises(ValueError):
            retune(reprice(pack(), {"x": 20}), 1.0, max_ratio=1.5)

    def test_inventory(self):
        raw = dict(RAW)
        raw["outcomes"] = [dict(o, stock=s) for o, s in zip(RAW["outcomes"], (80, 15, 5))]
        pk = pack_from_dict(raw)
        self.assertAlmostEqual(inventory_rtp(pk), 1.1)
        d = depletion(pk, 50, runs=300)
        self.assertLessEqual(d["p05"], d["median"])
        self.assertLessEqual(d["median"], d["p95"])
        self.assertIsNone(inventory_rtp(pack()))

    def test_audit_passes_fair_and_catches_short_chase(self):
        fair = ["c"] * 800 + ["r"] * 150 + ["x"] * 50
        self.assertIn("consistent", audit(pack(), fair).verdict)
        short = ["c"] * 830 + ["r"] * 150 + ["x"] * 20
        res = audit(pack(), short)
        self.assertIn("chase", res.verdict)
        self.assertIn("unknown", audit(pack(), fair + ["zzz"]).verdict.replace("not in the published", "unknown"))

    def test_roll_is_deterministic_and_uniform(self):
        self.assertEqual(roll("s", "c", 1), roll("s", "c", 1))
        self.assertNotEqual(roll("s", "c", 1), roll("s", "c", 2))
        xs = [roll("seed", "client", n) for n in range(4000)]
        self.assertTrue(all(0 <= x < 1 for x in xs))
        self.assertAlmostEqual(sum(xs) / len(xs), 0.5, delta=0.02)
        self.assertEqual(outcome_for(pack(), 0.0).name, "c")
        self.assertEqual(outcome_for(pack(), 0.97).name, "x")

    def test_verify(self):
        recs = []
        for n in range(5):
            seed = f"seed{n}"
            recs.append({"server_seed_hash": commit(seed), "server_seed": seed, "client_seed": "me",
                         "nonce": n, "result": outcome_for(pack(), roll(seed, "me", n)).name})
        self.assertEqual(verify(pack(), recs), [])
        recs[1]["server_seed"] = "other"
        recs[2]["result"] = "zzz"
        del recs[3]["server_seed"]
        bad = {b["nonce"]: b["problems"] for b in verify(pack(), recs)}
        self.assertEqual(sorted(bad), [1, 2, 3])
        self.assertIn("commitment", bad[1][0])

    def test_spending_flags(self):
        t = datetime(2026, 12, 1, 20)
        pulls = [{"user": "a", "time": t + timedelta(minutes=i), "price": 25.0, "value": 5.0} for i in range(12)]
        pulls += [{"user": "b", "time": t + timedelta(days=i), "price": 25.0, "value": 30.0} for i in range(5)]
        flags = spending_flags(pulls, Limits(day=200, week=1000, chase_pulls=10, chase_minutes=15, chase_loss=100))
        kinds = sorted((f["user"], f["kind"]) for f in flags)
        self.assertEqual(kinds, [("a", "fast losing streak"), ("a", "over day limit")])
        flags = spending_flags(pulls, Limits(personal={"b": 20}))
        self.assertIn(("b", "over day limit"), [(f["user"], f["kind"]) for f in flags])


if __name__ == "__main__":
    unittest.main()
