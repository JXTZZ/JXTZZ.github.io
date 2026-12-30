"""运行固定场景并保存 JSONL，或从 JSONL 重放。"""

import argparse
import json
from pathlib import Path

from agent import JsonObject, run_agent
from mock_model import ScriptedModel
from shop import make_registry


def replay_case(case: JsonObject) -> JsonObject:
    """组装模型与工具，运行一个场景并生成一条记录。"""
    case_id = case["id"]
    question = case["question"]
    script = case["script"]
    scripted_model = ScriptedModel(script)
    registry = make_registry()
    result = run_agent(question, scripted_model, registry)
    return {
        "case": case_id,
        "question": question,
        "script": script,
        "model_source": "mock",
        "tool_source": "local_mock",
        "model_calls": result["steps"],
        "run": result
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--cases", type=Path)
    source.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path, default=Path("traces.jsonl"))
    args = parser.parse_args()

    if args.replay is not None:
        with args.replay.open(encoding="utf-8") as source_file:
            for line_number, line in enumerate(source_file, start=1):
                record = json.loads(line)
                case = {
                    "id": record["case"],
                    "question": record["question"],
                    "script": record["script"],
                }
                if replay_case(case) != record:
                    raise SystemExit(f"第 {line_number} 行重放结果不一致：{case['id']}")
        print(f"重放通过：{args.replay}")
        return

    cases_path = args.cases or Path(__file__).with_name("cases.json")
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    records = [replay_case(case) for case in cases]
    with args.output.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"已生成 {len(records)} 条模拟记录：{args.output}")


if __name__ == "__main__":
    main()
