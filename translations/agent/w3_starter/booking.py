"""W3 预约助手。入口和模拟器已提供，练习在标有阶段名的函数里完成。"""
import argparse
import json
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path


def initial() -> dict:
    return {"date": None, "place": None, "confirmed": False, "evidence": None}


def validate(patch: dict) -> None:
    """输入是模拟解析器给出的字段变更。"""
    if not isinstance(patch, dict) or set(patch) - {"date", "place", "confirm", "check"}:
        raise ValueError("变更字段无效")
    for key in ("confirm", "check"):
        if key in patch and type(patch[key]) is not bool:
            raise ValueError(key)
    day = patch.get("date")
    if day is not None:
        if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
            raise ValueError("date")
    place = patch.get("place")
    if place is not None and (not isinstance(place, str) or not place.strip()):
        raise ValueError("place")


def lookup(day: str, place: str) -> str:
    """只读模拟查询。结果带上查询条件，便于检查旧证据。"""
    return f"{day}/{place}/可约"


def update(state: dict, patch: dict) -> dict:
    """Lab 完成日期、地点与确认。H1 增加证据刷新和失效。"""
    validate(patch)
    new_state = state.copy()
    old_key = (state["date"], state["place"])
    for key in ("date", "place"):
        if key in patch:
            new_state[key] = patch[key]
    new_key = (new_state["date"], new_state["place"])
    changed = old_key != new_key
    old_complete = all(x is not None for x in old_key)
    new_complete = all(x is not None for x in new_key)
    if not new_complete:
        new_state["confirmed"] = False
    elif old_complete and changed:
        new_state["confirmed"] = False
    elif "confirm" in patch:
        new_state["confirmed"] = patch["confirm"]
    if changed or not new_complete:
        new_state["evidence"] = None
    if patch.get("check") is True and new_complete:
        new_state["evidence"] = lookup(new_state["date"], new_state["place"])
    return new_state


def context(state: dict, text: str) -> dict:
    """H1 构造供回复模型使用的本轮输入。"""
    current = state.copy()
    missing = []
    if state["date"] is None:
        missing.append("日期")
    if state["place"] is None:
        missing.append("地点")
    return {
        "text": text,
        "current": current,
        "missing": missing
    }


def respond(view: dict) -> str:
    current = view["current"]
    if view["missing"]:
        return "请补充" + "、".join(view["missing"]) + "。"
    status = "已确认" if current["confirmed"] else "请重新核对并确认"
    return f"{current['date']}，{current['place']}，{status}。"


def load(db: sqlite3.Connection, sid: str) -> dict:
    """H2 返回包含 turn 和 state 的最新快照。"""
    sql = "SELECT payload FROM sessions WHERE sid = ?"
    cursor = db.execute(sql, (sid,))
    result = cursor.fetchone()
    if result is None:
        return {
            "turn": 0,
            "state": initial()
        }
    else:
        return json.loads(result[0])


def save(db: sqlite3.Connection, sid: str, snapshot: dict) -> None:
    """H2 写入或替换单个会话的快照，事务由调用方管理。"""
    payload = json.dumps(snapshot, ensure_ascii=False)
    sql = """
        INSERT INTO sessions (sid, payload)
        VALUES (?, ?)
        ON CONFLICT(sid)
        DO UPDATE SET payload = excluded.payload
    """
    db.execute(sql, (sid, payload))


def turn(db: sqlite3.Connection, event: dict) -> dict:
    """A3 处理一次输入，返回本轮记录。"""
    sid = event["sid"]
    text = event["text"]
    patch = event["patch"]
    before = load(db, sid)
    new_state = update(before["state"], patch)
    after = {
        "turn": before["turn"] + 1,
        "state": new_state
    }
    view = context(new_state, text)
    reply = respond(view)
    save(db, sid, after)
    return {
        "sid": sid,
        "before": before,
        "after": after,
        "view": view,
        "reply": reply
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("events", type=Path)
    args = parser.parse_args()
    with closing(sqlite3.connect(args.database)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS sessions (sid TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        for line in args.events.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            with db:
                record = turn(db, event)
            print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
