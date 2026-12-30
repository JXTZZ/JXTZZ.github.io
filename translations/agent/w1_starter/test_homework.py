import unittest
from unittest.mock import Mock

from agent import ToolFailure, ToolSpec, execute_call, run_agent
from mock_model import ScriptedModel
from test_lab import make_call


ITEM_SCHEMA = {
    "type": "object",
    "properties": {"quantity": {"type": "integer", "minimum": 1},
                   "size": {"type": "string", "enum": ["small", "large"]}},
    "required": ["quantity", "size"],
    "additionalProperties": False,
}


class HomeworkValidationTests(unittest.TestCase):
    def test_range_and_enum(self):
        handler = Mock(return_value={"accepted": True})
        registry = {"check_items": ToolSpec("检查数量和尺寸", ITEM_SCHEMA, handler)}
        for arguments, field in [({"quantity": 0, "size": "small"}, "quantity"),
                                 ({"quantity": 1, "size": "medium"}, "size"),
                                 ({"quantity": 1.0, "size": "small"}, "quantity")]:
            with self.subTest(arguments=arguments):
                result, executed = execute_call(make_call("i-1", "check_items", arguments), registry)
                self.assertEqual(result["error"]["code"], "INVALID_ARGUMENTS")
                self.assertIn(field, result["error"]["message"])
                self.assertIs(executed, False)
        handler.assert_not_called()

        result, executed = execute_call(make_call("i-2", "check_items", {"quantity": 1, "size": "small"}), registry)
        self.assertEqual(result, {"call_id": "i-2", "ok": True, "data": {"accepted": True}})
        self.assertIs(executed, True)
        handler.assert_called_once_with(quantity=1, size="small")

    def test_expected_business_failure_was_executed(self):
        handler = Mock(side_effect=ToolFailure("UNAVAILABLE", "该尺寸缺货"))
        registry = {"check_items": ToolSpec("检查数量和尺寸", ITEM_SCHEMA, handler)}
        result, executed = execute_call(make_call("i-1", "check_items", {"quantity": 1, "size": "large"}), registry)
        self.assertEqual(result, {"call_id": "i-1", "ok": False,
                                  "error": {"code": "UNAVAILABLE", "message": "该尺寸缺货"}})
        self.assertIs(executed, True)
        handler.assert_called_once_with(quantity=1, size="large")


class HomeworkLoopTests(unittest.TestCase):
    def setUp(self):
        self.handler = Mock(return_value={"accepted": True})
        self.registry = {"check_items": ToolSpec("检查数量和尺寸", ITEM_SCHEMA, self.handler)}
        self.arguments = {"quantity": 1, "size": "small"}

    def test_error_is_returned_before_valid_retry(self):
        rejected = make_call("bad-1", "check_items", {"quantity": 0, "size": "small"})
        corrected = make_call("good-1", "check_items", self.arguments)
        accepted = {"call_id": "good-1", "ok": True, "data": {"accepted": True}}
        script = ScriptedModel([
            {"response": rejected},
            {"response": corrected},
            {"after_result": accepted, "response": {"type": "answer", "text": "通过。"}},
        ])

        def check_error(messages, tools):
            if script.calls == 1:
                self.handler.assert_not_called()
                self.assertEqual(messages[-1]["role"], "tool")
                error = messages[-1]["content"]
                self.assertEqual(error["call_id"], "bad-1")
                self.assertIs(error["ok"], False)
                self.assertEqual(error["error"]["code"], "INVALID_ARGUMENTS")
            return script(messages, tools)

        run = run_agent("检查商品", check_error, self.registry)
        self.assertEqual((run["status"], run["steps"], script.calls), ("answer", 3, 3))
        self.assertEqual(run["executed_call_ids"], ["good-1"])
        self.handler.assert_called_once_with(**self.arguments)

    def test_clarify_finishes_without_execution(self):
        action = {"type": "clarify", "text": "请提供数量。"}
        model = ScriptedModel([{"response": action}])
        run = run_agent("查一下", model, self.registry)
        self.assertEqual((run["status"], run["text"], run["steps"]), ("clarify", action["text"], 1))
        self.assertEqual(run["executed_call_ids"], [])
        self.handler.assert_not_called()

    def test_last_tool_call_can_finish_but_next_model_response_is_unread(self):
        calls = [make_call(f"i-{n}", "check_items", self.arguments) for n in range(1, 5)]
        script = [{"response": call} for call in calls]
        script.append({"response": {"type": "answer", "text": "第 5 步"}})
        for budget in (2, 4):
            with self.subTest(budget=budget):
                self.handler.reset_mock()
                model = ScriptedModel(script)
                run = run_agent("检查商品", model, self.registry, max_steps=budget)
                self.assertEqual((run["status"], run["steps"], model.calls), ("step_limit", budget, budget))
                self.assertEqual(run["executed_call_ids"], [call["id"] for call in calls[:budget]])
                self.assertEqual(run["messages"][-1]["content"]["call_id"], f"i-{budget}")
                self.assertEqual(self.handler.call_count, budget)

    def test_answer_on_fourth_step_wins_over_step_limit(self):
        script = [{"response": make_call(f"i-{n}", "check_items", self.arguments)} for n in range(1, 4)]
        script.append({"response": {"type": "answer", "text": "第 4 步完成"}})
        model = ScriptedModel(script)
        run = run_agent("检查商品", model, self.registry)
        self.assertEqual((run["status"], run["steps"], model.calls), ("answer", 4, 4))
        self.assertEqual(self.handler.call_count, 3)

    def test_duplicate_id_stops_before_second_execution(self):
        call = make_call("i-1", "check_items", self.arguments)
        model = ScriptedModel([{"response": call}, {"response": call}])
        run = run_agent("检查商品", model, self.registry)
        self.assertEqual((run["status"], run["steps"], model.calls), ("protocol_error", 2, 2))
        self.assertEqual(run["executed_call_ids"], ["i-1"])
        self.assertEqual(run["messages"][-1], {"role": "assistant", "content": call})
        self.assertEqual(sum(message["role"] == "tool" for message in run["messages"]), 1)
        self.handler.assert_called_once_with(**self.arguments)

    def test_missing_or_invalid_id_stops_before_execution(self):
        for invalid_id in (None, "", " ", 42):
            with self.subTest(invalid_id=invalid_id):
                call = make_call(invalid_id, "check_items", self.arguments)
                if invalid_id is None:
                    del call["id"]
                model = ScriptedModel([{"response": call}])
                run = run_agent("检查商品", model, self.registry)
                self.assertEqual((run["status"], run["steps"], model.calls), ("protocol_error", 1, 1))
                self.assertEqual([message["role"] for message in run["messages"]], ["user", "assistant"])
                self.assertEqual(run["executed_call_ids"], [])
        self.handler.assert_not_called()

    def test_invalid_budget_is_rejected_before_asking_model(self):
        model = ScriptedModel([])
        for budget in (0, 5, True, 2.0):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                run_agent("检查商品", model, self.registry, max_steps=budget)
        self.assertEqual(model.calls, 0)


if __name__ == "__main__":
    unittest.main()
