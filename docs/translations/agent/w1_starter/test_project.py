import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from agent import execute_call
from replay import replay_case
from shop import make_registry
from test_lab import make_call


HERE = Path(__file__).resolve().parent
CASES = json.loads(HERE.joinpath("cases.json").read_text(encoding="utf-8"))


class ProjectTests(unittest.TestCase):
    def test_fixture_scenarios_and_trace(self):
        expected = {
            "direct": ("answer", 1, [], []),
            "clarify": ("clarify", 1, [], []),
            "inventory": ("answer", 2, ["inv-1"], []),
            "shipping": ("answer", 2, ["ship-1"], []),
            "two_step": ("answer", 3, ["inv-1", "ship-1"], []),
            "unknown_tool": ("answer", 2, [], ["UNKNOWN_TOOL"]),
            "bad_args": ("clarify", 2, [], ["INVALID_ARGUMENTS"]),
            "step_limit": ("step_limit", 4, ["limit-1", "limit-2", "limit-3", "limit-4"], []),
            "out_of_stock": ("answer", 2, ["inv-1"], []),
        }
        self.assertEqual({case["id"] for case in CASES}, set(expected))
        for case in CASES:
            with self.subTest(case=case["id"]):
                status, steps, executed_ids, error_codes = expected[case["id"]]
                registry = make_registry()
                spies = {name: Mock(wraps=spec.handler) for name, spec in registry.items()}
                tracked = {name: replace(spec, handler=spies[name]) for name, spec in registry.items()}
                with patch("replay.make_registry", return_value=tracked):
                    record = replay_case(case)

                run = record["run"]
                self.assertEqual(record["case"], case["id"])
                self.assertEqual(record["question"], case["question"])
                self.assertEqual(record["script"], case["script"])
                self.assertEqual((record["model_source"], record["tool_source"]), ("mock", "local_mock"))
                self.assertEqual((run["status"], run["steps"], record["model_calls"]), (status, steps, steps))
                self.assertEqual(run["executed_call_ids"], executed_ids)
                self.assertEqual(sum(spy.call_count for spy in spies.values()), len(executed_ids))

                messages = run["messages"]
                self.assertEqual(messages[0], {"role": "user", "content": case["question"]})
                actions = [message["content"] for message in messages if message["role"] == "assistant"]
                self.assertEqual(actions, [entry["response"] for entry in case["script"][:steps]])
                if status in {"answer", "clarify"}:
                    self.assertEqual(run["text"], actions[-1]["text"])

                call_ids = []
                results = []
                for index, message in enumerate(messages):
                    if message["role"] == "assistant" and message["content"]["type"] == "tool_call":
                        call = message["content"]
                        self.assertEqual(messages[index + 1]["role"], "tool")
                        self.assertEqual(messages[index + 1]["content"]["call_id"], call["id"])
                        call_ids.append(call["id"])
                    if message["role"] == "tool":
                        results.append(message["content"])
                self.assertEqual([result["call_id"] for result in results], call_ids)
                self.assertEqual(len(set(call_ids)), len(call_ids))
                self.assertEqual([result["error"]["code"] for result in results if not result["ok"]], error_codes)

                if case["id"] == "two_step":
                    spies["get_inventory"].assert_called_once_with(sku="A100")
                    spies["quote_shipping"].assert_called_once_with(destination="remote", weight_g=1500)
                if case["id"] == "out_of_stock":
                    spies["quote_shipping"].assert_not_called()

    def test_business_and_shipping_edges(self):
        registry = make_registry()
        missing, executed = execute_call(make_call("inv-x", "get_inventory", {"sku": "X999"}), registry)
        self.assertIs(executed, True)
        self.assertEqual(missing["call_id"], "inv-x")
        self.assertIs(missing["ok"], False)
        self.assertEqual(missing["error"]["code"], "SKU_NOT_FOUND")
        shipping, executed = execute_call(
            make_call("ship-x", "quote_shipping", {"destination": "local", "weight_g": 501}), registry
        )
        self.assertIs(executed, True)
        self.assertEqual(shipping, {"call_id": "ship-x", "ok": True, "data": {"currency": "CNY", "fee_fen": 800}})

        bad_inputs = [
            ("get_inventory", {}, "sku"),
            ("quote_shipping", {"destination": "overseas", "weight_g": 500}, "destination"),
            ("quote_shipping", {"destination": "local", "weight_g": 0}, "weight_g"),
            ("quote_shipping", {"destination": "local", "weight_g": 500, "sku": "A100"}, "sku"),
        ]
        for name, arguments, field in bad_inputs:
            with self.subTest(name=name, arguments=arguments):
                spy = Mock(wraps=registry[name].handler)
                tracked = {name: replace(registry[name], handler=spy)}
                result, executed = execute_call(make_call("bad-x", name, arguments), tracked)
                self.assertIs(executed, False)
                self.assertEqual(result["error"]["code"], "INVALID_ARGUMENTS")
                self.assertIn(field, result["error"]["message"])
                spy.assert_not_called()

    def test_command_line_writes_and_replays_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "traces.jsonl"
            script = [sys.executable, str(HERE / "replay.py")]
            created = subprocess.run(script + ["--output", str(target)], capture_output=True, text=True)
            self.assertEqual(created.returncode, 0, created.stderr)
            records = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
            self.assertEqual({record["case"] for record in records}, {case["id"] for case in CASES})
            self.assertEqual(len(records), len(CASES))
            checked = subprocess.run(script + ["--replay", str(target)], capture_output=True, text=True)
            self.assertEqual(checked.returncode, 0, checked.stderr)

            records[0]["run"]["steps"] += 1
            target.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
                              encoding="utf-8")
            mismatched = subprocess.run(script + ["--replay", str(target)], capture_output=True, text=True)
            self.assertNotEqual(mismatched.returncode, 0)
            self.assertIn("第 1 行", mismatched.stderr)


if __name__ == "__main__":
    unittest.main()
