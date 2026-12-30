import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import evaluate as ev

ITEM = {"day": "2027-01-02", "place": "东馆"}
CALL = {"name": "book", "args": ITEM}
GOLD = {"status": "done", "records": [ITEM], "calls": [CALL]}


def row(uid, result, tool=True, args=True):
    return {"id": uid, "score": {"result": result, "tool": tool, "args": args}}


class Lab(unittest.TestCase):
    def check(self, gold, trace, expected):
        original = deepcopy((gold, trace))
        for _ in range(2):
            actual = ev.grade(gold, trace)
            self.assertEqual(actual, dict(zip(("result", "tool", "args"), expected)))
            for value in actual.values():
                self.assertTrue(value is None or type(value) is bool)
            self.assertEqual((gold, trace), original)

    def test_success(self):
        trace = deepcopy(GOLD)
        trace["calls"][0]["args"] = dict(reversed(list(ITEM.items())))
        self.check(GOLD, trace, (True, True, True))

    def test_claim_and_duplicate(self):
        for records in ([], [ITEM, ITEM]):
            self.check(GOLD, dict(GOLD, records=records), (False, True, True))

    def test_wrong_tool_or_count(self):
        for calls in ([], [CALL, CALL], [dict(CALL, name="lookup")]):
            self.check(GOLD, dict(GOLD, calls=calls), (True, False, False))

    def test_wrong_args(self):
        for args in ({"day": ITEM["day"]}, dict(ITEM, place="西馆"), dict(ITEM, extra="x")):
            self.check(GOLD, dict(GOLD, calls=[dict(CALL, args=args)]), (True, True, False))

    def test_ask(self):
        ask = {"status": "ask", "records": [], "calls": []}
        self.check(ask, ask, (True, True, None))
        self.check(ask, dict(ask, calls=[CALL]), (True, False, None))
        self.check(ask, dict(ask, status="done"), (False, True, None))


class Summary(unittest.TestCase):
    def test_counts(self):
        rows = [row("a", True), row("b", False, False, False), row("c", True, False, None)]
        self.assertEqual(ev.summarize(rows), {"result": [2, 3], "tool": [1, 3], "args": [1, 2]})

    def test_empty(self):
        self.assertEqual(ev.summarize([]), {"result": [0, 0], "tool": [0, 0], "args": [0, 0]})
        self.assertEqual(ev.summarize([row("a", True, True, None)])["args"], [0, 0])


class Pairs(unittest.TestCase):
    def test_reordered(self):
        left = [row("a", True), row("b", False), row("c", True), row("d", False)]
        right = [row("d", False), row("a", True), row("b", True), row("c", False)]
        self.assertEqual(ev.paired(left, right), {"both": 1, "gain": 1, "loss": 1, "neither": 1})
        self.assertEqual(ev.paired(left, left[::-1]), {"both": 2, "gain": 0, "loss": 0, "neither": 2})

    def test_bad_ids(self):
        a, b = row("a", True), row("b", False)
        for left, right in [([a], [b]), ([a, a], [a]), ([a], [a, a]), ([a], [])]:
            with self.assertRaises(ValueError):
                ev.paired(left, right)


class Project(unittest.TestCase):
    def setUp(self):
        self.tasks = json.loads((ev.ROOT / "dev.json").read_text(encoding="utf-8"))

    def test_pair_and_trace(self):
        before = deepcopy(self.tasks)
        with patch("evaluate.run", wraps=ev.run) as spy:
            report = ev.compare(self.tasks)
            self.assertEqual(spy.call_count, 2 * len(self.tasks))
        self.assertEqual(before, self.tasks)
        self.assertEqual(report, ev.compare(self.tasks))
        for version, flag in [("baseline", False), ("variant", True)]:
            rows = report[version]
            self.assertEqual([r["id"] for r in rows], [t["id"] for t in self.tasks])
            for task, row_data in zip(self.tasks, rows):
                self.assertEqual(row_data["scene"], task["scene"])
                trace = ev.run(task["input"], reset_on_change=flag)
                self.assertEqual(row_data["trace"], trace)
                self.assertEqual(row_data["score"], ev.grade(task["gold"], trace))
            self.assertEqual(report["summary"][version], ev.summarize(rows))
        self.assertEqual(report["summary"]["pairs"], ev.paired(report["baseline"], report["variant"]))

    def test_gold_does_not_drive_agent(self):
        alternate = deepcopy(self.tasks)
        alternate[0]["gold"] = {"status": "ask", "records": [], "calls": []}
        first, second = ev.compare(self.tasks), ev.compare(alternate)
        for key in ("baseline", "variant"):
            self.assertEqual(first[key][0]["trace"], second[key][0]["trace"])
            self.assertNotEqual(first[key][0]["score"], second[key][0]["score"])

    def test_dev_sanity(self):
        report = ev.compare(self.tasks)
        self.assertEqual(report["summary"]["baseline"]["result"], [3, 8])
        self.assertEqual(report["summary"]["variant"]["result"], [4, 8])
        self.assertEqual(report["summary"]["pairs"], {"both": 3, "gain": 1, "loss": 0, "neither": 4})


if __name__ == "__main__":
    unittest.main()
