import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import booking as app

ROOT = Path(__file__).parent.resolve()
DAY = "2026-12-23"
NEW = "2026-12-25"


def confirmed():
    return dict(date=DAY, place="东馆", confirmed=True, evidence=None)


class Lab(unittest.TestCase):
    def test_fill(self):
        first = app.update(app.initial(), {"date": DAY, "confirm": True})
        self.assertEqual(first, dict(app.initial(), date=DAY))
        self.assertEqual(app.update(first, {"place": "东馆", "confirm": True}), confirmed())

    def test_change_and_copy(self):
        old = confirmed()
        result = app.update(old, {"date": NEW, "confirm": True})
        self.assertEqual(old, confirmed())
        self.assertEqual(result, dict(old, date=NEW, confirmed=False))
        self.assertIsNot(app.update(old, {}), old)

    def test_same_clear_cancel(self):
        old = confirmed()
        self.assertEqual(app.update(old, {"date": DAY}), old)
        self.assertEqual(app.update(old, {"place": None}), dict(old, place=None, confirmed=False))
        self.assertEqual(app.update(old, {"confirm": False}), dict(old, confirmed=False))

    def test_invalid(self):
        for bad in [{"date": "2026-02-30"}, {"place": " "}, {"confirmed": True}, {"confirm": 1}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                app.update(confirmed(), bad)


class Evidence(unittest.TestCase):
    def test_refresh(self):
        old = dict(confirmed(), evidence=app.lookup(DAY, "东馆"))
        self.assertEqual(app.update(old, {"place": "东馆"}), old)
        self.assertIsNone(app.update(old, {"date": NEW})["evidence"])
        self.assertIsNone(app.update(old, {"place": "西馆"})["evidence"])
        with patch("booking.lookup", wraps=app.lookup) as spy:
            changed = app.update(old, {"date": NEW, "check": True})
            spy.assert_called_once_with(NEW, "东馆")
            self.assertEqual(changed["evidence"], app.lookup(NEW, "东馆"))
            self.assertFalse(changed["confirmed"])

    def test_incomplete(self):
        with patch("booking.lookup") as spy:
            self.assertIsNone(app.update(confirmed(), {"date": None, "check": True})["evidence"])
            spy.assert_not_called()

    def test_view(self):
        state = dict(app.initial(), place="西馆")
        view = app.context(state, "就西馆")
        self.assertEqual(view, {"text": "就西馆", "current": state, "missing": ["日期"]})
        view["current"]["place"] = "东馆"
        self.assertEqual(state["place"], "西馆")
        self.assertEqual(app.context(app.initial(), "预约")["missing"], ["日期", "地点"])


class Storage(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.db"
            sid = "甲'组"
            with closing(sqlite3.connect(path)) as db:
                db.execute("CREATE TABLE sessions (sid TEXT PRIMARY KEY, payload TEXT NOT NULL)")
                self.assertEqual(app.load(db, sid), {"turn": 0, "state": app.initial()})
                with db:
                    app.save(db, sid, {"turn": 1, "state": app.initial()})
                    app.save(db, "B", {"turn": 1, "state": app.initial()})
                    app.save(db, sid, {"turn": 2, "state": confirmed()})
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(app.load(db, sid), {"turn": 2, "state": confirmed()})
                self.assertEqual(app.load(db, "B"), {"turn": 1, "state": app.initial()})

    def test_rollback(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE sessions (sid TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            with self.assertRaises(RuntimeError), db:
                app.save(db, "A", {"turn": 1, "state": confirmed()})
                raise RuntimeError("模拟写入后异常")
            self.assertEqual(app.load(db, "A")["turn"], 0)


class Project(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "state.db"

    def run_file(self, name):
        events = (ROOT / name).read_text(encoding="utf-8").splitlines()
        output = subprocess.check_output(
            [sys.executable, "-B", str(ROOT / "booking.py"), str(self.path), str(ROOT / name)],
            text=True, encoding="utf-8"
        )
        rows = [json.loads(line) for line in output.splitlines()]
        self.assertEqual(len(rows), len(events))
        for line, row in zip(events, rows):
            event = json.loads(line)
            self.assertEqual(row["sid"], event["sid"])
            self.assertEqual(row["before"]["turn"] + 1, row["after"]["turn"])
            self.assertEqual(row["view"], app.context(row["after"]["state"], event["text"]))
            self.assertEqual(row["reply"], app.respond(row["view"]))
        return rows

    def test_three(self):
        one, two, three = self.run_file("three.jsonl")
        self.assertEqual(one["view"]["missing"], ["地点"])
        self.assertEqual(one["after"], two["before"])
        self.assertEqual(two["after"]["state"], dict(confirmed(), evidence=app.lookup(DAY, "东馆")))
        self.assertEqual(two["after"], three["before"])
        self.assertEqual(three["after"], {"turn": 3, "state": dict(confirmed(), date=NEW, confirmed=False)})

    def test_isolation(self):
        a, b, a2, b2 = self.run_file("mixed.jsonl")
        self.assertEqual([r["after"]["turn"] for r in (a, b, a2, b2)], [1, 1, 2, 2])
        self.assertEqual(a["after"], a2["before"])
        self.assertEqual(b["after"], b2["before"])
        self.assertEqual(a2["after"]["state"], dict(app.initial(), place="东馆", date=NEW))
        self.assertEqual(b2["after"]["state"], dict(confirmed(), place="西馆", date="2026-12-24"))

    def test_restart(self):
        last = self.run_file("before.jsonl")[-1]["after"]
        self.assertEqual(last, {"turn": 2, "state": dict(confirmed(), evidence=app.lookup(DAY, "东馆"))})
        row = self.run_file("after.jsonl")[0]
        self.assertEqual(row["before"], last)
        self.assertEqual(row["after"], {"turn": 3, "state": dict(confirmed(), date=NEW, confirmed=False)})
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(app.load(db, "A"), row["after"])


if __name__ == "__main__":
    unittest.main()
