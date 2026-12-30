"""W7 学员实现区。只用 Python 标准库。"""
import json
import math
import statistics
from pathlib import Path

from environment import action_text, prompt, replay, well_formed

ROOT = Path(__file__).resolve().parent


def score(query: dict, trace: dict) -> dict:
    action = trace["action"]
    observation = trace["observation"]
    format_ok = well_formed(action)
    action_ok = (
        format_ok
        and action["name"] == "room_status"
        and action["arguments"] == query
        and observation["status"] == "ok"
    )
    answer_ok = action_ok and trace["answer"] == observation["available"]
    return {
        "format": int(format_ok),
        "action_ok": action_ok,
        "answer_ok": answer_ok,
        "reward": 2 * action_ok + answer_ok,
    }


def _check_finite(values) -> None:
    if any(value is None or not math.isfinite(value) for value in values):
        raise ValueError("输入必须是有限数值")


def advantages(rewards: list[float]) -> list[float]:
    if not rewards:
        raise ValueError("rewards 不能为空")
    _check_finite(rewards)

    std = statistics.pstdev(rewards)
    if std == 0:
        return [0.0] * len(rewards)

    mean = statistics.mean(rewards)
    return [(reward - mean) / std for reward in rewards]


def dpo_loss(chosen: float, rejected: float, ref_chosen: float,
             ref_rejected: float, beta: float = 0.1) -> float:
    _check_finite((chosen, rejected, ref_chosen, ref_rejected, beta))
    if beta <= 0:
        raise ValueError("beta 必须大于 0")

    policy_gap = chosen - rejected
    reference_gap = ref_chosen - ref_rejected
    z = beta * (policy_gap - reference_gap)
    return max(0.0, -z) + math.log1p(math.exp(-abs(z)))


def evaluate(groups: list[dict]) -> dict:
    rows = []
    seen_groups = set()
    pair = None

    for group in groups:
        gid = group["id"]
        query = group["query"]
        candidates = group["candidates"]

        if gid in seen_groups:
            raise ValueError("Duplicate group id")
        seen_groups.add(gid)

        if len(candidates) < 4:
            raise ValueError("Too few candidates")

        seen_candidates = set()
        group_rows = []
        rewards = []

        for candidate in candidates:
            cid = candidate["id"]

            if cid in seen_candidates:
                raise ValueError("Duplicate candidate id")
            seen_candidates.add(cid)

            trace = replay(query, candidate)
            result = score(query, trace)

            row = {
                "group": gid,
                "id": cid,
                "trace": trace,
                **result
            }

            group_rows.append(row)
            rewards.append(result["reward"])

        for row, advantage in zip(group_rows, advantages(rewards)):
            row["advantage"] = advantage

        rows.extend(group_rows)

        if gid == "G1":
            actions = {
                c["id"]: c["action"]
                for c in candidates
            }

            pair = {
                "prompt": prompt(query),
                "chosen": action_text(actions["a"]),
                "rejected": action_text(actions["b"])
            }

    return {
        "rows": rows,
        "pair": pair
    }



def main():
    groups = json.loads((ROOT / "groups.json").read_text(encoding="utf-8"))
    report = evaluate(groups)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (ROOT / "report.json").write_text(text + "\n", encoding="utf-8")
    fields = ["group", "id", "format", "action_ok", "answer_ok", "reward", "advantage"]
    print("\t".join(fields))
    for row in report["rows"]:
        print("\t".join(str(row[field]) for field in fields))


if __name__ == "__main__":
    main()
