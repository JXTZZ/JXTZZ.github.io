import json
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path

from summary import accept, pack, parse, summarize

ROOT = Path(__file__).resolve().parent
OK = {"run": "A", "id": "1", "status": "ok"}
FAIL = dict(OK, status="error", error="timeout")
HALF = {"total": 2, "ok": 1, "rate": 0.5, "errors": {"timeout": 1}}
FULL = {"total": 1, "ok": 1, "rate": 1.0, "errors": {}}
CASES = {
    "empty": {"bad": 0, "duplicates": 0, "runs": {}},
    "dirty": {"bad": 3, "duplicates": 0, "runs": {"A": HALF}},
    "repeat": {"bad": 0, "duplicates": 2, "runs": {"A": HALF, "B": FULL}},
}


class Lab(unittest.TestCase):
    def test_good(self):
        for event in (OK, FAIL, dict(OK, note="值班", error=None)):
            self.assertEqual(parse(json.dumps(event)), event)

    def test_json(self):
        for line in ("", "  \n", "{", "null", "0", "[]", '"x"', "{}{}"):
            with self.subTest(line=line):
                self.assertIsNone(parse(line))

    def test_fields(self):
        for obj in ({}, dict(OK, run=" "), dict(OK, id=1), dict(OK, id=""),
                    dict(OK, status=[]), dict(OK, status="done"), dict(OK, error="x"),
                    dict(OK, status="error"), dict(FAIL, error=" "), dict(FAIL, error=3)):
            with self.subTest(obj=obj):
                self.assertIsNone(parse(json.dumps(obj)))


class Keys(unittest.TestCase):
    def test_first(self):
        seen = set()
        self.assertIs(accept(OK, seen), True)
        self.assertIs(accept(FAIL, seen), False)
        self.assertEqual(seen, {("A", "1")})

    def test_scope(self):
        seen = {("A", "1")}
        self.assertTrue(accept(dict(OK, run="B"), seen))
        self.assertTrue(accept(dict(OK, id="2"), seen))
        self.assertEqual(len(seen), 3)


class Counts(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(pack(0, Counter()), {"total": 0, "ok": 0, "rate": None, "errors": {}})

    def test_many(self):
        c = Counter(["timeout", "timeout", "schema"])
        row = pack(2, c)
        self.assertEqual(row, {"total": 5, "ok": 2, "rate": 0.4,
                              "errors": {"timeout": 2, "schema": 1}})
        c.clear()
        self.assertEqual(row["errors"]["timeout"], 2)
        self.assertEqual(pack(1, Counter()), FULL)


class Project(unittest.TestCase):
    def test_files(self):
        for name, expected in CASES.items():
            with self.subTest(name=name), (ROOT / "cases" / (name + ".jsonl")).open(encoding="utf-8") as f:
                self.assertEqual(summarize(f), expected)

    def test_only_bad(self):
        self.assertEqual(summarize(iter(["\n", "[]", "bad"])),
                         {"bad": 3, "duplicates": 0, "runs": {}})

    def test_stream(self):
        def stream():
            yield json.dumps(FAIL)
            yield json.dumps(dict(FAIL, error=None))
            yield json.dumps(dict(FAIL, id="2"))
            yield json.dumps(dict(OK, id="3"))
        self.assertEqual(summarize(stream()), {"bad": 1, "duplicates": 0, "runs": {
            "A": {"total": 3, "ok": 1, "rate": 1 / 3, "errors": {"timeout": 2}}}})

    def test_cli(self):
        for name, expected in CASES.items():
            data = (ROOT / "cases" / (name + ".jsonl")).read_bytes()
            result = subprocess.run([sys.executable, "-B", str(ROOT / "summary.py")],
                                    input=data, capture_output=True, timeout=5, check=True)
            self.assertEqual(json.loads(result.stdout), expected)


if __name__ == "__main__":
    unittest.main()
