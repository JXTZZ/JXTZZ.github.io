import json
import math
import unittest
from unittest.mock import patch

from rag import ROOT, BM25, accept, ask, evaluate, mock_reader, split_chunks, tokenize


class Lab(unittest.TestCase):
    def test_chunks(self):
        raw = " P08| VPN 说明。\r\n\r\nP02|续借\n细则。 "
        self.assertEqual(split_chunks(raw), {"P08": "VPN 说明。", "P02": "续借 细则。"})
        self.assertEqual(split_chunks("  "), {})

    def test_bad_chunks(self):
        for raw in ("P01|a\n\nP01|b", "|a", "P01| ", "缺少分隔符"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                split_chunks(raw)

    def test_tokens(self):
        self.assertEqual(tokenize("图书馆 VPN-2，借！"), ["图书", "书馆", "vpn", "2", "借"])
        self.assertEqual(tokenize("A12 设备 设备"), ["a12", "设备", "设备"])
        self.assertEqual(tokenize("！"), [])

    def test_stats(self):
        index = BM25({"A": "vpn VPN 设备", "B": "设备"})
        self.assertEqual(index.tf["A"]["vpn"], 2)
        self.assertEqual(dict(index.df), {"vpn": 1, "设备": 2})
        self.assertEqual(index.length, {"A": 3, "B": 1})
        self.assertEqual(index.avgdl, 2)
        self.assertEqual(BM25({}).avgdl, 0)


class Ranking(unittest.TestCase):
    def setUp(self):
        self.index = BM25({"A": "x y", "B": "x x y a b c d e"})

    def test_score(self):
        self.assertAlmostEqual(self.index.score("X x", "A"), math.log(1.2) * 2.2 / 1.66)
        self.assertAlmostEqual(self.index.score("a", "B"), math.log(2) * 2.2 / 2.74)
        self.assertAlmostEqual(self.index.score("x a", "B"),
                               math.log(1.2) * 4.4 / 3.74 + math.log(2) * 2.2 / 2.74)
        self.assertEqual(self.index.score("missing", "B", k1=0), 0)

    def test_ranking(self):
        self.assertEqual(self.index.search("x")[0][0], "A")
        self.assertEqual(self.index.search("x", b=0)[0][0], "B")
        first = self.index.search("x", k1=0, k=1)
        self.assertEqual([pid for pid, _ in first], ["A"])
        self.assertAlmostEqual(first[0][1], math.log(1.2))
        self.assertEqual([pid for pid, _ in BM25({"Z": "x", "A": "x"}).search("x")], ["A", "Z"])

    def test_edges(self):
        self.assertEqual(BM25({}).search("x"), [])
        self.assertEqual(BM25({"A": "!"}).search("x"), [])
        for query in ("", "???", "absent"):
            self.assertEqual(self.index.search(query), [])
        self.assertEqual(self.index.search("x", k=0), [])


class Evidence(unittest.TestCase):
    def test_accept(self):
        proposal = {"pid": "A", "quote": "期限：3天", "answer": "3天"}
        self.assertEqual(accept({"A": "期限：3天。"}, proposal),
                         {"status": "answered", **proposal})

    def test_reject(self):
        ctx = {"A": "期限：3天。"}
        valid = {"pid": "A", "quote": "期限：3天", "answer": "3天"}
        for proposal in (None, {}, {**valid, "pid": "B"}, {**valid, "quote": "借期：3天"},
                         {**valid, "answer": "4天"}, {**valid, "quote": ""}, {**valid, "answer": " "}):
            with self.subTest(proposal=proposal):
                self.assertEqual(accept(ctx, proposal), {
                    "status": "insufficient", "pid": None, "quote": None, "answer": "资料不足，无法确认。"
                })


class Project(unittest.TestCase):
    def test_only_retrieved_context(self):
        chunks = {"A": "图书 借期：3天。", "B": "图书 费用：2元。"}
        index = BM25(chunks)
        with patch.object(index, "search", return_value=[("B", 1.0)]), \
                patch("rag.mock_reader", wraps=mock_reader) as reader:
            row = ask(index, "图书的借期是多少？")
            reader.assert_called_once_with("图书的借期是多少？", {"B": chunks["B"]})
            self.assertEqual(row["status"], "insufficient")
            self.assertEqual(row["top3"], ["B"])

    def test_metrics_with_miss_and_wrong_answer(self):
        gold = {"a": {"pid": "A", "answer": "1天"}, "b": {"pid": "B", "answer": "2天"},
                "c": {"pid": None, "answer": None}}
        rows = [
            dict(id="c", top3=["A"], status="insufficient", pid=None, answer="资料不足，无法确认。"),
            dict(id="a", top3=["A"], status="answered", pid="A", answer="2天"),
            dict(id="b", top3=["A"], status="insufficient", pid=None, answer="资料不足，无法确认。"),
        ]
        self.assertEqual(evaluate(rows, gold), {"hit": 1, "correct": 0, "answerable": 2,
                                               "abstained": 1, "unanswerable": 1})

    def test_report(self):
        chunks = split_chunks((ROOT / "rules.txt").read_text(encoding="utf-8"))
        gold = json.loads((ROOT / "gold.json").read_text(encoding="utf-8"))
        report = json.loads((ROOT / "report.json").read_text(encoding="utf-8"))
        rows = report["rows"]
        self.assertEqual(len(rows), 12)
        self.assertEqual({r["id"] for r in rows}, set(gold))
        self.assertEqual(len(gold), 12)
        index = BM25(chunks)
        for row in rows:
            expected = gold[row["id"]]
            self.assertEqual(row["source"], "mock")
            self.assertEqual(row["top3"], [pid for pid, _ in index.search(row["question"])])
            if expected["pid"] is None:
                self.assertIsNone(expected["answer"])
                self.assertEqual(row["status"], "insufficient")
                self.assertIsNone(row["pid"])
                self.assertIsNone(row["quote"])
            else:
                self.assertIn(expected["pid"], row["top3"])
                self.assertEqual(row["status"], "answered")
                self.assertEqual(row["pid"], expected["pid"])
                self.assertEqual(row["answer"], expected["answer"])
                self.assertIn(row["quote"], chunks[row["pid"]])
                self.assertIn(row["answer"], row["quote"])
        self.assertEqual(report["metrics"], {"hit": 9, "correct": 9, "answerable": 9,
                                             "abstained": 3, "unanswerable": 3})
