"""W4 练习。使用文件数据库，每次请求建立独立连接。"""
import json
import sqlite3
import time
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Annotated, Callable, Literal
from uuid import uuid4

import httpx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field


class Booking(BaseModel):
    model_config = ConfigDict(extra="forbid")
    day: date
    place: Literal["东馆", "西馆"]
    people: int = Field(strict=True, ge=1, le=8)


def canonical(body: Booking) -> str:
    """Lab：把校验后的业务字段编码成稳定的 JSON 字符串。"""
    return json.dumps(
        body.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def receipt(body: Booking) -> dict:
    return {"booking_id": uuid4().hex, **body.model_dump(mode="json")}


def initialize(path: Path) -> None:
    with closing(sqlite3.connect(path)) as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS bookings (
                request_key TEXT PRIMARY KEY NOT NULL,
                params TEXT NOT NULL,
                result TEXT NOT NULL
            )
        """)


def store(path: Path, key: str, body: Booking) -> dict:
    """H1：事务内比较并保存。成功返回已提交的回执。"""
    params = canonical(body)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT params, result FROM bookings WHERE request_key = ?",
            (key,),
        ).fetchone()
        if row is None:
            result = receipt(body)
            db.execute(
                "INSERT INTO bookings (request_key, params, result) VALUES (?, ?, ?)",
                (key, params, json.dumps(result, ensure_ascii=False)),
            )
        else:
            saved_params, saved_result = row
            if saved_params != params:
                raise HTTPException(status_code=409, detail="已有键但参数不同")
            result = json.loads(saved_result)
    return result


def submit(send: Callable, key: str, payload: dict, sleep=time.sleep) -> httpx.Response:
    """H2：有限重试。send(key, payload) 返回 Response 或抛出异常。"""
    for delay in (0.1, 0.2):
        try:
            response = send(key, payload)
        except httpx.ReadTimeout:
            pass
        else:
            if response.status_code != 503:
                return response
        sleep(delay)
    return send(key, payload)


def create_app(path: Path, *, preview=False, after_commit=None) -> FastAPI:
    initialize(path)
    app = FastAPI()

    @app.post("/bookings", status_code=201)
    def book(body: Booking, key: Annotated[str, Header(alias="Idempotency-Key",
                                                      pattern=r"^[A-Za-z0-9_-]{1,64}$")]):
        if preview:
            return receipt(body)
        else:
            try:
                result = store(path, key, body)
            except sqlite3.OperationalError as e:
                if getattr(e, "sqlite_errorcode", None) == sqlite3.SQLITE_BUSY:
                    raise HTTPException(status_code=503, detail="数据库繁忙")
                raise
            if after_commit is not None:
                after_commit()
            return result

    return app
