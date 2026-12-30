import unittest
from unittest.mock import Mock

from agent import ToolSpec, execute_call, run_agent
from mock_model import ScriptedModel


SQUARE_SCHEMA = {
    "type": "object",
    "properties": {"n": {"type": "integer"}},
    "required": ["n"],
    "additionalProperties": False,
}


def make_call(call_id, name, arguments):
    return {"type": "tool_call", "id": call_id, "name": name, "arguments": arguments}


class LabTests(unittest.TestCase):
    def setUp(self):
        self.square = Mock(side_effect=lambda n: {"value": n * n})
        self.registry = {"square": ToolSpec("计算整数的平方", SQUARE_SCHEMA, self.square)}

    def test_direct_answer(self):
        action = {"type": "answer", "text": "我可以算平方。"}
        model = ScriptedModel([{"response": action}])
        result = run_agent("你能做什么？", model, self.registry)
        self.assertEqual((result["status"], result["text"], result["steps"]), ("answer", action["text"], 1))
        self.assertEqual(result["messages"], [
            {"role": "user", "content": "你能做什么？"},
            {"role": "assistant", "content": action},
        ])
        self.assertEqual(model.calls, 1)
        self.assertEqual(result["executed_call_ids"], [])
        self.square.assert_not_called()

    def test_single_call_and_feedback(self):
        call = make_call("square-1", "square", {"n": 3})
        tool_result = {"call_id": "square-1", "ok": True, "data": {"value": 9}}
        answer = {"type": "answer", "text": "9"}
        model = ScriptedModel([
            {"response": call},
            {"after_result": tool_result, "response": answer},
        ])

        def check_tools(messages, tools):
            self.assertEqual(tools, [{
                "name": "square", "description": "计算整数的平方", "input_schema": SQUARE_SCHEMA,
            }])
            return model(messages, tools)

        result = run_agent("3 的平方是多少？", check_tools, self.registry)
        self.assertEqual(result, {
            "status": "answer",
            "text": "9",
            "steps": 2,
            "messages": [
                {"role": "user", "content": "3 的平方是多少？"},
                {"role": "assistant", "content": call},
                {"role": "tool", "content": tool_result},
                {"role": "assistant", "content": answer},
            ],
            "executed_call_ids": ["square-1"],
        })
        self.assertEqual(model.calls, 2)
        self.square.assert_called_once_with(n=3)

    def test_bad_arguments_never_execute(self):
        for arguments, field in [({}, "n"), ({"n": "3"}, "n"), ({"n": True}, "n"),
                                 ({"n": 3, "extra": 1}, "extra"), ([3], "arguments")]:
            with self.subTest(arguments=arguments):
                result, executed = execute_call(make_call("bad-1", "square", arguments), self.registry)
                self.assertEqual(result["call_id"], "bad-1")
                self.assertIs(result["ok"], False)
                self.assertEqual(result["error"]["code"], "INVALID_ARGUMENTS")
                self.assertIn(field, result["error"]["message"])
                self.assertIs(executed, False)
        self.square.assert_not_called()

    def test_unknown_tool_never_executes(self):
        result, executed = execute_call(make_call("bad-2", "missing", {"n": 3}), self.registry)
        self.assertEqual(result["call_id"], "bad-2")
        self.assertIs(result["ok"], False)
        self.assertEqual(result["error"]["code"], "UNKNOWN_TOOL")
        self.assertIn("missing", result["error"]["message"])
        self.assertIs(executed, False)
        self.square.assert_not_called()


if __name__ == "__main__":
    unittest.main()
