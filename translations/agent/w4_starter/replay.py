"""A4 故障实验。分别在两个新进程打开同一个数据库。"""
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from fastapi.testclient import TestClient

from booking import create_app

KEY = "request-47"
BODY = {"day": "2026-12-30", "place": "东馆", "people": 3}


def disconnect():
    raise httpx.ReadTimeout("模拟提交后响应丢失")


def inspect_db(path):
    with closing(sqlite3.connect(path)) as db:
        return db.execute("SELECT request_key, params, result FROM bookings ORDER BY request_key").fetchall()


def worker(phase, path):
    hook = disconnect if phase == "lost" else None
    with TestClient(create_app(path, after_commit=hook)) as client:
        try:
            response = client.post("/bookings", json=BODY, headers={"Idempotency-Key": KEY})
        except httpx.ReadTimeout:
            print(json.dumps({"phase": phase, "observed": "timeout"}))
        else:
            print(json.dumps({"phase": phase, "observed": response.status_code,
                              "body": response.json()}, ensure_ascii=False))


def run():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "bookings.db"
        for phase in ("lost", "retry"):
            line = subprocess.check_output(
                [sys.executable, "-B", __file__, phase, str(path)], text=True, encoding="utf-8"
            )
            event = json.loads(line)
            rows = inspect_db(path)
            print(json.dumps({**event, "count": len(rows)}, ensure_ascii=False))
            if phase == "lost":
                assert event["observed"] == "timeout"
                assert len(rows) == 1
                request_key, params, result = rows[0]
                assert request_key == KEY
                assert json.loads(params) == BODY
                original_receipt = json.loads(result)
                for field in BODY:
                    assert original_receipt[field] == BODY[field]
                assert isinstance(original_receipt["booking_id"], str)
                assert original_receipt["booking_id"].strip()
                committed_rows = rows
            else:
                assert event["observed"] == 201
                assert event["body"] == original_receipt
                assert rows == committed_rows
        print("重放通过")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        worker(sys.argv[1], Path(sys.argv[2]))
