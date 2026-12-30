"""按运行汇总 JSONL 日志，每个尝试只计入第一条合法记录。"""
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field


@dataclass
class _RunStats:
    ok: int = 0
    errors: Counter[str] = field(default_factory=Counter)


def _nonblank(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def parse(line: str) -> dict | None:
    """校验单行事件。仅用 strip 判空，保留原始字段值。"""
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return None

    if not isinstance(event, dict):
        return None
    if not _nonblank(event.get("run")) or not _nonblank(event.get("id")):
        return None

    status = event.get("status")
    error = event.get("error")
    if status == "ok":
        return event if error is None else None
    if status == "error" and _nonblank(error):
        return event
    return None


def accept(event: dict, seen: set[tuple[str, str]]) -> bool:
    key = (event["run"], event["id"])
    if key in seen:
        return False
    seen.add(key)
    return True


def pack(ok: int, errors: Counter[str]) -> dict:
    total = ok + sum(errors.values())
    return {
        "total": total,
        "ok": ok,
        "rate": ok / total if total else None,
        "errors": dict(errors),
    }


def summarize(lines: Iterable[str]) -> dict:
    bad = duplicates = 0
    seen = set()
    runs = defaultdict(_RunStats)

    for line in lines:
        event = parse(line)
        if event is None:
            bad += 1
            continue
        if not accept(event, seen):
            duplicates += 1
            continue

        stats = runs[event["run"]]
        if event["status"] == "ok":
            stats.ok += 1
        else:
            stats.errors[event["error"]] += 1

    return {
        "bad": bad,
        "duplicates": duplicates,
        "runs": {run: pack(stats.ok, stats.errors) for run, stats in runs.items()},
    }


if __name__ == "__main__":
    print(json.dumps(summarize(sys.stdin), ensure_ascii=False))
