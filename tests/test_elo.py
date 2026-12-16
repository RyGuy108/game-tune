import math
import os
import tempfile
import unittest

from gametune.elo import Attempt, EloConfig, Model, item_report, load_attempts, simulate, zone_report


class EloTest(unittest.TestCase):
    def test_first_update_matches_hand_calculation(self):
        m = Model()
        p = m.update(Attempt("ann", "q1", "fractions", True))
        self.assertAlmostEqual(p, 0.5)
        self.assertAlmostEqual(m.ability[("ann", "fractions")], 0.5)     # step a=1 times error 0.5
        self.assertAlmostEqual(m.difficulty["q1"], -0.5)
        self.assertAlmostEqual(m.step(20), 1 / (1 + 0.05 * 20))

    def test_skills_are_separate(self):
        m = Model()
        m.update(Attempt("ann", "q1", "fractions", True))
        self.assertEqual(m.ability[("ann", "ratios")], 0.0)

    def test_choose_hits_the_target(self):
        m = Model(EloConfig(target=0.75))
        for i, d in enumerate([-2, -1, 0, 1, 2]):
            m.item_skill[f"q{i}"] = "x"
            m.difficulty[f"q{i}"] = d
        m.ability[("ann", "x")] = 1.0
        # wanted difficulty = 1 - logit(0.75) = -0.0986
        self.assertEqual(m.choose("ann", "x"), "q2")
        m.history["ann"].append("q2")
        self.assertIn(m.choose("ann", "x"), ("q1", "q3"))

    def test_mastery_needs_evidence_and_skill(self):
        m = Model()
        for i in range(5):
            m.item_skill[f"q{i}"] = "x"
        m.ability[("ann", "x")] = 5.0
        self.assertFalse(m.mastered("ann", "x"))
        m.ability_n[("ann", "x")] = 10
        self.assertTrue(m.mastered("ann", "x"))
        m.ability[("ann", "x")] = 1.0
        self.assertFalse(m.mastered("ann", "x"))

    def test_item_report_flags_easy_questions(self):
        m = Model()
        for s in range(60):
            m.update(Attempt(f"s{s}", "easy", "x", True, t=s))
            m.update(Attempt(f"s{s}", "fair", "x", s % 3 != 0, t=s + 0.5))
        flags = {f.item: f.flag for f in item_report(m)}
        self.assertEqual(flags, {"easy": "too easy", "fair": "ok"})

    def test_adaptive_beats_fixed_order(self):
        fixed = simulate(learners=80, items=60, answers=40, policy="fixed", seed=3)
        adaptive = simulate(learners=80, items=60, answers=40, policy="adaptive", seed=3)
        self.assertGreater(adaptive.in_zone, fixed.in_zone + 0.1)
        self.assertGreater(adaptive.difficulty_corr, 0.8)
        self.assertLess(abs(adaptive.right_rate - 0.75), 0.06)

    def test_recovers_difficulty_order(self):
        import random
        rng = random.Random(5)
        true_d = {"a": -1.5, "b": 0.0, "c": 1.5}
        m = Model()
        t = 0
        for s in range(400):
            theta = rng.gauss(0, 1)
            for q, d in true_d.items():
                m.update(Attempt(f"s{s}", q, "x", rng.random() < 1 / (1 + math.exp(-(theta - d))), t=t))
                t += 1
        self.assertLess(m.difficulty["a"], m.difficulty["b"])
        self.assertLess(m.difficulty["b"], m.difficulty["c"])

    def test_load_and_zone_report(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.csv")
            with open(path, "w") as f:
                f.write("learner,item,skill,correct,grade,t\n")
                for s in range(20):
                    for q in range(10):
                        f.write(f"s{s},q{q},x,{'true' if (s + q) % 4 else 'false'},{4 + s % 2},{s * 10 + q}\n")
            attempts = load_attempts(path)
        self.assertEqual(len(attempts), 200)
        self.assertTrue(attempts[1].correct)
        self.assertFalse(attempts[0].correct)
        zones = zone_report(attempts)
        self.assertEqual([z.group for z in zones], ["4", "5"])
        self.assertTrue(all(0 <= z.in_zone <= 1 for z in zones))


if __name__ == "__main__":
    unittest.main()
