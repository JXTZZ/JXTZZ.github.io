import json
import unittest
from copy import deepcopy

import audit
from codec import ROOT, encode, tokenizer


def read(name):
    return [json.loads(line) for line in (ROOT / name).read_text(encoding="utf-8").splitlines()]


def replace_at(item, path, value):
    changed = deepcopy(item)
    node = changed
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return changed


class Lab(unittest.TestCase):
    def test_valid(self):
        for item in read("seed.jsonl"):
            before = deepcopy(item)
            self.assertIsNone(audit.validate(item))
            self.assertEqual(item, before)

    def test_pairing(self):
        sample = read("seed.jsonl")[0]
        for path, value in [
            (["tools"], []), (["kind"], "direct"), (["messages", 1, "role"], "assistant"),
            (["messages", 3, "tool_call_id"], "other"), (["messages", 3, "content"], "{"),
            (["messages", 3, "content"], '{"available":1}'),
            (["messages", 4, "content"], " "), (["messages", 1, "content"], "<|im_end|>"),
            (["messages"], sample["messages"][:3]), (["messages", 2, "tool_calls"], []),
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                audit.validate(replace_at(sample, path, value))

    def test_arguments(self):
        sample = read("seed.jsonl")[0]
        base = ["messages", 2, "tool_calls", 0, "function"]
        for args in [{}, "{}", {"day":"2027-02-30","place":"西馆"},
                     {"day":"2027-01-11","place":"南馆"}, {"day":1,"place":"东馆"},
                     {"day":"2027-01-11","place":"东馆","x":0}]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                audit.validate(replace_at(sample, base + ["arguments"], args))
        with self.assertRaises(ValueError):
            audit.validate(replace_at(sample, base + ["name"], "reserve"))


class Labels(unittest.TestCase):
    def test_unshifted(self):
        self.assertEqual(audit.make_labels([7, 8, 9, 9], [1, 1, 1, 0], [0, 1, 1, 1]),
                         [-100, 8, 9, -100])

    def test_invalid(self):
        for ids, attention, mask in [([1], [], [1]), ([1], [1], [2]),
                                     ([1, 2], [1, 1], [1, 0]), ([1, 2], [1, 0], [0, 1])]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                audit.make_labels(ids, attention, mask)


class Audit(unittest.TestCase):
    def setUp(self):
        self.row = encode(read("seed.jsonl")[0])
        r = self.row
        r["labels"] = audit.make_labels(r["input_ids"], r["attention_mask"], r["assistant_masks"])

    def test_real(self):
        self.assertIsNone(audit.check(self.row))
        self.assertEqual(sum(self.row["assistant_masks"]), 55)
        self.assertEqual(self.row["input_ids"][172], tokenizer().eos_token_id)
        self.assertEqual(self.row["labels"][172], tokenizer().eos_token_id)

    def test_corrupt_both(self):
        for i in (5, 110, 126, 129, 172, 180, 198, 208, 209, 211):
            row = deepcopy(self.row)
            enabled = 1 - row["assistant_masks"][i]
            row["assistant_masks"][i] = enabled
            row["labels"][i] = row["input_ids"][i] if enabled else -100
            with self.subTest(index=i), self.assertRaises(ValueError):
                audit.check(row)

    def test_length_and_attention(self):
        for field in ("labels", "attention_mask", "input_ids", "assistant_masks"):
            row = deepcopy(self.row)
            row[field].pop()
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.check(row)
        for key, i, value in [("attention_mask", 210, 1), ("labels", 129, 0),
                              ("attention_mask", 110, 0)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.check(replace_at(self.row, [key, i], value))


class Project(unittest.TestCase):
    def test_collection(self):
        samples = read("samples.jsonl")
        before = deepcopy(samples)
        rows = audit.prepare(samples)
        self.assertEqual(samples, before)
        self.assertGreaterEqual(len(rows), 12)
        self.assertEqual([r["id"] for r in rows], [s["id"] for s in samples])
        for sample, row in zip(samples, rows):
            self.assertEqual(sample["kind"], row["kind"])
            for key, value in encode(sample).items():
                self.assertEqual(row[key], value)
            audit.check(row)

    def test_rejected_sets(self):
        samples = read("samples.jsonl")
        for bad in (samples[:4], samples + [samples[0]],
                    [dict(samples[0], id=str(i)) for i in range(12)],
                    samples + [dict(samples[0], id="extra", tools=[])]):
            with self.assertRaises(ValueError):
                audit.prepare(bad)

    def test_export(self):
        output = read("report/labeled.jsonl")
        self.assertEqual(output, audit.prepare(read("samples.jsonl")))
        for kind in audit.KINDS:
            row = next(r for r in output if r["kind"] == kind)
            text = (ROOT / "report" / f"{kind}.txt").read_text(encoding="utf-8")
            self.assertIn(row["rendered"], text)
            self.assertIn(audit.table(row), text)


if __name__ == "__main__":
    unittest.main()
