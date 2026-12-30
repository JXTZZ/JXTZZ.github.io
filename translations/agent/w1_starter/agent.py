"""Lab 和 Homework 共用的本地工具调用运行器骨架。"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any


JsonObject = dict[str, Any]
Model = Callable[[list[JsonObject], list[JsonObject]], JsonObject]


@dataclass(frozen=True)
class ToolSpec:
    description: str
    input_schema: JsonObject
    handler: Callable[..., JsonObject]


Registry = Mapping[str, ToolSpec]


class ToolFailure(Exception):
    """工具已被调用，但业务操作失败。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def tool_definitions(registry: Registry) -> list[JsonObject]:
    return [
        {"name": name, "description": spec.description, "input_schema": spec.input_schema}
        for name, spec in registry.items()
    ]


def validate_input(schema: JsonObject, arguments: object) -> str | None:
    if not isinstance(arguments, dict):
        return "arguments must be a dictionary"
    properties = schema.get("properties", {})
    for required in schema.get("required", []):
        if required not in arguments:
            return f"missing required argument: {required}"
    for key, value in arguments.items():
        if key not in properties:
            if schema.get("additionalProperties") is False:
                return f"unexpected argument: {key}"
            continue
        expected_type = properties[key].get("type")
        if expected_type == "integer" and type(value) is not int:
            return f"argument {key} must be an integer"
        if expected_type == "number" and type(value) not in (int, float):
            return f"argument {key} must be a number"
        if expected_type == "string" and not isinstance(value, str):
            return f"argument {key} must be a string"
        if type(value) in (int, float) and "minimum" in properties[key]:
            minimum = properties[key]["minimum"]
            if value < minimum:
                return f"argument {key} must be greater than or equal to {minimum}"
        if "enum" in properties[key] and value not in properties[key]["enum"]:
            return f"argument {key} must be one of {properties[key]['enum']}"
    return None


def execute_call(call: JsonObject, registry: Registry) -> tuple[JsonObject, bool]:
    call_id = call["id"]
    name = call["name"]
    arguments = call["arguments"]
    if name not in registry:
        return {
            "call_id": call_id,
            "ok": False,
            "error": {
                "code": "UNKNOWN_TOOL",
                "message": f"unknown tool: {name}"
            }
        }, False
    tool = registry[name]
    schema = tool.input_schema
    handler = tool.handler
    error = validate_input(schema, arguments)
    if error is not None:
        return {
            "call_id": call_id,
            "ok": False,
            "error": {
                "code": "INVALID_ARGUMENTS",
                "message": error
            }
        }, False
    try:
        result = handler(**arguments)
    except ToolFailure as e:
        return {
            "call_id": call_id,
            "ok": False,
            "error": {
                "code": e.code,
                "message": str(e)
            }
        }, True
    return {
        "call_id": call_id,
        "ok": True,
        "data": result
    }, True

def run_agent(
    question: str, model: Model, registry: Registry, *, max_steps: int = 4
) -> JsonObject:
    """消费模型动作，回传工具结果，并返回完整运行记录。"""
    if type(max_steps) is not int or not 1 <= max_steps <= 4:
        raise ValueError("max_steps must be an integer between 1 and 4")
    messages = [{"role": "user", "content": question}]
    tools = tool_definitions(registry)
    executed_call_ids: list[str] = []
    seen_call_id: set[str] = set()

    step = 0
    while step < max_steps:
        step += 1
        action = model(messages, tools)
        messages.append({"role": "assistant", "content": action})

        if action["type"] in ("answer", "clarify"):
            status = action["type"]
            text = action["text"]
            break

        # 本地模型每次只返回一个工具动作，下一轮需要看到对应结果。
        if action["type"] == "tool_call":
            if not isinstance(action.get("id"), str) or not action.get("id").strip() or action.get("id") in seen_call_id:
                status = "protocol_error"
                text = "Invalid or duplicate tool call id"
                break
            seen_call_id.add(action["id"])
            result, executed = execute_call(action, registry)
            if executed:
                executed_call_ids.append(action["id"])
            messages.append({"role": "tool", "content": result})
    else:
        status = "step_limit"
        text = "已达到最大步数。"

    return {
        "status": status,
        "text": text,
        "steps": step,
        "messages": messages,
        "executed_call_ids": executed_call_ids,
    }
