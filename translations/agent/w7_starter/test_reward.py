import json
import math
import unittest
from copy import deepcopy

from environment import action_text, prompt, replay
from reward import ROOT, advantages, dpo_loss, evaluate, score


def tasks():
    return json.loads((ROOT / "groups.json").read_text(encoding="utf-8"))


class Lab(unittest.TestCase):
    def test_seed(self):
        group = tasks()[0]
        for candidate, expected in zip(group["candidates"], [
            (1, True, True, 3), (1, False, False, 0),
            (0, False, False, 0), (1, True, False, 2)
        ], strict=True):
            trace = replay(group["query"], candidate)
            before = deepcopy(trace)
            result = score(group["query"], trace)
            self.assertEqual(result, dict(zip(("format", "action_ok", "answer_ok", "reward"), expected)))
            self.assertEqual(trace, before)

    def test_invalid_and_unknown(self):
        query = tasks()[0]["query"]
        for action, fmt in [({}, 0), ({"name": "lookup", "arguments": query}, 1),
                            ({"name": "room_status", "arguments": {"day": "bad"}}, 0)]:
            trace = replay(query, {"id": "x", "action": action, "answer": True})
            self.assertEqual(score(query, trace), dict(format=fmt, action_ok=False, answer_ok=False, reward=0))

    def test_false_and_failed_execution(self):
        query = {"day": "2027-01-19", "place": "西馆"}
        action = {"name": "room_status", "arguments": query}
        trace = replay(query, {"id": "x", "action": action, "answer": False})
        self.assertEqual(score(query, trace)["reward"], 3)
        trace["observation"] = {"status": "unavailable"}
        self.assertEqual(score(query, trace)["reward"], 0)


class GroupMath(unittest.TestCase):
    def test_scale(self):
        for scores in ([3, 0, 0, 2], [5, 2, 2, 4], [6, 0, 0, 4]):
            result = advantages(list(scores))
            for actual, expected in zip(result, [7, -5, -5, 3], strict=True):
                self.assertAlmostEqual(actual, expected / math.sqrt(27))
            self.assertAlmostEqual(sum(result), 0)
        self.assertEqual(advantages([-1, 1]), [-1, 1])

    def test_ties(self):
        for scores in ([3] * 4, [0] * 4, [0.1] * 3, [1]):
            self.assertEqual(advantages(scores), [0.0] * len(scores))

    def test_invalid(self):
        for scores in ([], [1, math.nan], [math.inf, 1], [-math.inf]):
            with self.assertRaises(ValueError):
                advantages(scores)


class Preference(unittest.TestCase):
    def test_reference(self):
        self.assertAlmostEqual(dpo_loss(-5, -8, -4, -7), math.log(2))
        self.assertAlmostEqual(dpo_loss(-2, -6, -3, -5, 0.5), math.log1p(math.exp(-1)))
        self.assertGreater(dpo_loss(-6, -2, -5, -3, 0.5), math.log(2))

    def test_extreme(self):
        self.assertAlmostEqual(dpo_loss(-2001, -1, -3, -3, 1), 2000)
        self.assertAlmostEqual(dpo_loss(-1, -2001, -3, -3, 1), 0)
        self.assertAlmostEqual(dpo_loss(-3, -4, -3, -3), math.log1p(math.exp(-0.1)))

    def test_invalid(self):
        for value in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                dpo_loss(-2, -3, -3, -4, value)
        with self.assertRaises(ValueError):
            dpo_loss(-math.inf, -1, -2, -2)


class Project(unittest.TestCase):
    def test_report(self):
        data = tasks()
        self.assertEqual([g["id"] for g in data], ["G1", "G2", "G3"])
        before = deepcopy(data)
        report = evaluate(data)
        self.assertEqual(data, before)
        self.assertEqual(json.loads((ROOT / "report.json").read_text(encoding="utf-8")), report)
        self.assertEqual(len(report["rows"]), sum(len(g["candidates"]) for g in data))
        for group in data:
            key = group["id"]
            candidates = group["candidates"]
            rows = [r for r in report["rows"] if r["group"] == key]
            self.assertGreaterEqual(len(rows), 4)
            self.assertEqual([r["id"] for r in rows], [c["id"] for c in candidates])
            self.assertEqual(len({r["id"] for r in rows}), len(rows))
            choices = {(action_text(c["action"]), c["answer"]) for c in candidates}
            self.assertEqual(len(choices), len(rows))
            rewards = []
            for candidate, row in zip(candidates, rows):
                trace = replay(group["query"], candidate)
                self.assertEqual(row["trace"], trace)
                for field, expected in score(group["query"], trace).items():
                    self.assertEqual(row[field], expected)
                rewards.append(row["reward"])
            for row, value in zip(rows, advantages(rewards)):
                self.assertTrue(math.isfinite(row["advantage"]))
                self.assertAlmostEqual(row["advantage"], value)
            if key == "G2":
                self.assertIn(3, rewards)
                self.assertIn(2, rewards)
                self.assertTrue(any(r["format"] and not r["action_ok"] for r in rows))
                self.assertTrue(any(r["trace"]["action"] is None for r in rows))
            if key == "G3":
                self.assertEqual(set(rewards), {0})
                self.assertTrue(all(r["advantage"] == 0 for r in rows))

    def test_pair(self):
        group = tasks()[0]
        pair = evaluate(tasks())["pair"]
        self.assertEqual(pair["prompt"], prompt(group["query"]))
        for field, index in [("chosen", 0), ("rejected", 1)]:
            expected = group["candidates"][index]["action"]
            self.assertEqual(pair[field], action_text(expected))
            self.assertEqual(json.loads(pair[field]), expected)

    def test_bad_groups(self):
        for defect in ("short", "duplicate", "duplicate_group"):
            data = tasks()
            if defect == "short":
                data[1]["candidates"] = data[1]["candidates"][:3]
            elif defect == "duplicate":
                data[0]["candidates"][1]["id"] = data[0]["candidates"][0]["id"]
            else:
                data[1]["id"] = data[0]["id"]
            with self.assertRaises(ValueError):
                evaluate(data)


if __name__ == "__main__":
    unittest.main()
