"""只读模拟环境。候选只能给出动作和答复，观测由环境生成。"""
import json
from datetime import date

ROOMS = {
    "2027-01-18": {"东馆": True, "西馆": True},
    "2027-01-19": {"东馆": True, "西馆": False},
    "2027-01-20": {"东馆": False, "西馆": True},
}


def valid_args(args):
    if not isinstance(args, dict) or set(args) != {"day", "place"}:
        return False
    try:
        return (date.fromisoformat(args["day"]).isoformat() == args["day"]
                and args["place"] in ("东馆", "西馆"))
    except (ValueError, TypeError):
        return False


def well_formed(action):
    return (isinstance(action, dict) and set(action) == {"name", "arguments"}
            and isinstance(action["name"], str) and bool(action["name"].strip())
            and valid_args(action["arguments"]))


def replay(query, candidate):
    """每次独立重放。只允许 0 或 1 次调用，answer 是对是否可约的布尔判断。"""
    if not valid_args(query) or query["day"] not in ROOMS:
        raise ValueError("任务超出模拟日历")
    if set(candidate) != {"id", "action", "answer"} or type(candidate["answer"]) is not bool:
        raise ValueError("候选字段或回答类型错误")
    action = candidate["action"]
    outcome = {"status": "skipped"}
    if action is not None:
        if not well_formed(action):
            outcome = {"status": "invalid"}
        elif action["name"] != "room_status":
            outcome = {"status": "unknown"}
        else:
            args = action["arguments"]
            if args["day"] in ROOMS:
                outcome = {"status": "ok", "available": ROOMS[args["day"]][args["place"]]}
            else:
                outcome = {"status": "unavailable"}
    return {"id": candidate["id"], "action": action, "observation": outcome,
            "answer": candidate["answer"]}


def prompt(query):
    return (f"请先调用 room_status 查询{query['day']}{query['place']}研讨室是否可约。"
            "仅输出包含 name 和 arguments 的 JSON，arguments 含 day 和 place。")


def action_text(action):
    return json.dumps(action, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
