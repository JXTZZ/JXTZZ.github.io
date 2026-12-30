"""供三个实践阶段共用的离线模型替身。"""

from copy import deepcopy

from agent import JsonObject


class ScriptedModel:
    def __init__(self, script: list[JsonObject]) -> None:
        self.script = script
        self.calls = 0

    def __call__(self, messages: list[JsonObject], tools: list[JsonObject]) -> JsonObject:
        if self.calls >= len(self.script):
            raise AssertionError("固定响应已用完，运行器继续请求了模型。")
        entry = self.script[self.calls]
        self.calls += 1
        if "after_result" in entry:
            expected = {"role": "tool", "content": entry["after_result"]}
            if messages[-1] != expected:
                raise AssertionError(f"模型期望先收到 {expected!r}，实际为 {messages[-1]!r}")
        return deepcopy(entry["response"])
