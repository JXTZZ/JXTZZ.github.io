"""W5 学员实现区。入口只在评测时把 gold 传给评分器。"""
import argparse
import hashlib
import json
from pathlib import Path

from simulator import run

ROOT = Path(__file__).resolve().parent
CONFIG = {"model": "script-v1", "tools": "local-v1", "trials": 1, "seed": None}


def grade(gold: dict, trace: dict) -> dict:
    result_ok = (gold["records"] == trace["records"]) and (gold["status"] == trace["status"])
    gold_tool = [gold_dict["name"] for gold_dict in gold["calls"]]
    trace_tool = [trace_dict["name"] for trace_dict in trace["calls"]]
    tool_ok = gold_tool == trace_tool
    if not gold["calls"]:
        args_ok = None
    elif not tool_ok:
        args_ok = False
    else:
        gold_args = [gold_dict["args"] for gold_dict in gold["calls"]]
        trace_args = [trace_dict["args"] for trace_dict in trace["calls"]]
        args_ok = gold_args == trace_args
    return {
        "result": result_ok,
        "tool": tool_ok,
        "args": args_ok
    }


def summarize(rows: list[dict]) -> dict:
    ans = {
        "result": [0, 0],
        "tool": [0, 0],
        "args": [0, 0]
    }
    for row in rows:
        for key in ans:
            value = row["score"][key]
            if value is not None:
                ans[key][1] += 1
                ans[key][0] += int(value)
    return ans


def paired(left: list[dict], right: list[dict]) -> dict:
    def build_map(rows):
        record = {}
        for row in rows:
            if row["id"] in record:
                raise ValueError("重复 ID")
            record[row["id"]] = row["score"]["result"]
        return record
    left_map = build_map(left)
    right_map = build_map(right)
    if left_map.keys() != right_map.keys():
        raise ValueError("ID 集合不同")
    ans = {
        "both": 0,
        "gain": 0,
        "loss": 0,
        "neither": 0
    }
    for key, l in left_map.items():
        r = right_map[key]
        if l and r:
            ans["both"] += 1
        elif not l and r:
            ans["gain"] += 1
        elif l and not r:
            ans["loss"] += 1
        else:
            ans["neither"] += 1
    return ans


def compare(tasks: list[dict]) -> dict:
    def evaluate(task, reset_on_change):
        trace = run(task["input"], reset_on_change=reset_on_change)
        return {
            "id": task["id"],
            "scene": task["scene"],
            "trace": trace,
            "score": grade(task["gold"], trace)
        }
    baseline = []
    variant = []
    for task in tasks:
        baseline.append(evaluate(task, False))
        variant.append(evaluate(task, True))
    return {
        "baseline": baseline,
        "variant": variant,
        "summary": {
            "baseline": summarize(baseline),
            "variant": summarize(variant),
            "pairs": paired(baseline, variant)
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["dev", "freeze", "holdout"])
    mode = parser.parse_args().mode
    manifest = ROOT / "freeze.json"
    files = ["dev.json", "holdout.json", "simulator.py", "evaluate.py"]
    fingerprints = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files}
    if mode == "freeze":
        with manifest.open("x", encoding="utf-8") as file:
            json.dump(fingerprints, file, indent=2)
        return
    if mode == "holdout" and json.loads(manifest.read_text()) != fingerprints:
        raise SystemExit("文件与冻结清单不一致，请核对本次实验版本。")
    tasks = json.loads((ROOT / f"{mode}.json").read_text(encoding="utf-8"))
    report = compare(tasks)
    report.update(split=mode, config=CONFIG, fingerprints=fingerprints)
    (ROOT / f"{mode}_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
