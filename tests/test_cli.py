import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest

from gametune.cli import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(ROOT, "examples")


class CliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        spec = importlib.util.spec_from_file_location("mk", os.path.join(EX, "make_examples.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls.data = mod.main(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_cli(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = main(list(args))
        return code, out.getvalue()

    def test_learn_fit_flags_easy_questions(self):
        code, out = self.run_cli("learn", "fit", os.path.join(self.data, "attempts.csv"), "--json")
        data = json.loads(out)
        easy = {i["item"] for i in data["items"] if i["flag"] == "too easy"}
        self.assertTrue({"mult-00", "frac-00"} & easy)
        grades = {z["group"]: z for z in data["by_grade"]}
        self.assertGreater(grades["9"]["too_easy"], grades["4"]["too_easy"])

    def test_learn_simulate(self):
        code, out = self.run_cli("learn", "simulate", "--learners", "40", "--answers", "30", "--json")
        rows = {r["policy"]: r for r in json.loads(out)}
        self.assertGreater(rows["adaptive"]["in_zone"], rows["fixed"]["in_zone"])

    def test_packs_ev_and_retune(self):
        code, out = self.run_cli("packs", "ev", os.path.join(EX, "pack.json"))
        self.assertIn("107.0% of the price", out)
        new = os.path.join(self.tmp.name, "new.json")
        code, out = self.run_cli("packs", "retune", os.path.join(EX, "pack.json"),
                                 "--prices", os.path.join(EX, "prices.json"), "--write", new)
        self.assertEqual(code, 0)
        self.assertIn("BELOW the claimed return", out)
        code, out = self.run_cli("packs", "ev", new, "--json")
        self.assertAlmostEqual(json.loads(out)["rtp"], 1.0, places=4)

    def test_audit_catches_the_short_chase_tier(self):
        code, out = self.run_cli("packs", "audit", os.path.join(EX, "pack.json"),
                                 os.path.join(self.data, "pulls.csv"))
        self.assertEqual(code, 2)
        self.assertIn("(chase)", out)

    def test_verify_finds_the_tampered_roll(self):
        code, out = self.run_cli("packs", "verify", os.path.join(EX, "pack.json"),
                                 os.path.join(self.data, "rolls.jsonl"))
        self.assertEqual(code, 2)
        self.assertIn("nonce 31", out)

    def test_limits(self):
        code, out = self.run_cli("limits", os.path.join(self.data, "pulls.csv"), "--json")
        flags = json.loads(out)
        self.assertEqual({f["user"] for f in flags}, {"p007", "p019", "p042"})
        self.assertIn("fast losing streak", {f["kind"] for f in flags})

    def test_stock(self):
        code, out = self.run_cli("packs", "stock", os.path.join(EX, "pack_stock.json"), "--pulls", "100")
        self.assertIn("Return on stock now 107.0%", out)


if __name__ == "__main__":
    unittest.main()
