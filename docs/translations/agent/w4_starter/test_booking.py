import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from fastapi import HTTPException
from fastapi.testclient import TestClient

import booking
from booking import Booking, canonical, create_app, initialize, store, submit
from replay import BODY, KEY, inspect_db

HEADERS = {"Idempotency-Key": KEY}
OTHER = {**BODY, "people": 4}


class FileCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.db"
        initialize(self.path)


class Lab(FileCase):
    def test_model(self):
        with TestClient(create_app(self.path, preview=True)) as client:
            response = client.post("/bookings", json=BODY, headers=HEADERS)
            self.assertEqual(response.status_code, 201)
            data = response.json()
            self.assertTrue(data.pop("booking_id"))
            self.assertEqual(data, BODY)
            self.assertEqual(client.post("/bookings", json=BODY).status_code, 422)
            for key in ("bad key", "a" * 65):
                response = client.post("/bookings", json=BODY, headers={"Idempotency-Key": key})
                self.assertEqual(response.status_code, 422)
            for bad in [{}, {**BODY, "day": "2026-02-30"}, {**BODY, "place": "南馆"},
                        {**BODY, "extra": 1}, *[{**BODY, "people": n} for n in (0, 9, True, "3")]]:
                with self.subTest(bad=bad):
                    self.assertEqual(client.post("/bookings", json=bad, headers=HEADERS).status_code, 422)
            self.assertEqual(inspect_db(self.path), [])

    def test_canonical(self):
        expected = json.dumps(BODY, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        self.assertEqual(canonical(Booking(**dict(reversed(list(BODY.items()))))), expected)


class Storage(FileCase):
    def test_repeat(self):
        with patch("booking.receipt", wraps=booking.receipt) as issue:
            original = store(self.path, KEY, Booking(**BODY))
            self.assertEqual(store(self.path, KEY, Booking(**BODY)), original)
            self.assertEqual(issue.call_count, 1)
        rows = inspect_db(self.path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][:2], (KEY, canonical(Booking(**BODY))))
        self.assertEqual(json.loads(rows[0][2]), original)

    def test_conflict_and_new_key(self):
        first = store(self.path, KEY, Booking(**BODY))
        before = inspect_db(self.path)
        with self.assertRaises(HTTPException) as caught:
            store(self.path, KEY, Booking(**OTHER))
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(inspect_db(self.path), before)
        self.assertNotEqual(store(self.path, "new", Booking(**BODY)), first)
        self.assertEqual(len(inspect_db(self.path)), 2)

    def test_concurrent(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(store, self.path, KEY, Booking(**BODY)) for _ in range(2)]
            self.assertEqual(jobs[0].result(), jobs[1].result())
        self.assertEqual(len(inspect_db(self.path)), 1)


class Retry(unittest.TestCase):
    def test_recovery(self):
        send = Mock(side_effect=[httpx.ReadTimeout("lost"), httpx.Response(503), httpx.Response(201)])
        waits = []
        self.assertEqual(submit(send, KEY, BODY, waits.append).status_code, 201)
        self.assertEqual(waits, [0.1, 0.2])
        self.assertEqual([c.args for c in send.call_args_list], [(KEY, BODY)] * 3)

    def test_stop(self):
        for code in (201, 409, 422, 500, 503):
            with self.subTest(code=code):
                send = Mock(return_value=httpx.Response(code))
                waits = []
                self.assertEqual(submit(send, KEY, BODY, waits.append).status_code, code)
                self.assertEqual(send.call_count, 3 if code == 503 else 1)
                self.assertEqual(waits, [0.1, 0.2] if code == 503 else [])

    def test_timeout(self):
        send = Mock(side_effect=httpx.ReadTimeout("lost"))
        waits = []
        with self.assertRaises(httpx.ReadTimeout):
            submit(send, KEY, BODY, waits.append)
        self.assertEqual(send.call_count, 3)
        self.assertEqual(waits, [0.1, 0.2])


class Project(FileCase):
    def test_invalid(self):
        with TestClient(create_app(self.path)) as client:
            response = client.post("/bookings", headers=HEADERS, json=OTHER | {"people": 0})
            self.assertEqual(response.status_code, 422)
            self.assertEqual(inspect_db(self.path), [])

    def test_first_and_busy(self):
        with TestClient(create_app(self.path)) as client:
            def send(key, payload):
                return client.post("/bookings", headers={"Idempotency-Key": key}, json=payload)

            busy = sqlite3.OperationalError("database is locked")
            busy.sqlite_errorcode = sqlite3.SQLITE_BUSY
            with patch("booking.store", side_effect=[busy, busy, busy]):
                self.assertEqual(submit(send, KEY, BODY, lambda _: None).status_code, 503)
            self.assertEqual(inspect_db(self.path), [])
            response = send(KEY, BODY)
            self.assertEqual(response.status_code, 201)
            data = response.json()
            rows = inspect_db(self.path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(json.loads(rows[0][2]), data)
            self.assertTrue(data.pop("booking_id"))
            self.assertEqual(data, BODY)

    def test_lost_restart(self):
        committed = []

        def lose_response():
            committed.extend(inspect_db(self.path))
            raise httpx.ReadTimeout("模拟响应丢失")

        with TestClient(create_app(self.path, after_commit=lose_response)) as client:
            with self.assertRaises(httpx.ReadTimeout):
                client.post("/bookings", headers=HEADERS, json=BODY)
        self.assertEqual(len(committed), 1)
        self.assertEqual(committed[0][0], KEY)
        self.assertEqual(json.loads(committed[0][1]), BODY)
        with TestClient(create_app(self.path)) as client:
            retry = client.post("/bookings", headers=HEADERS, json=BODY)
            self.assertEqual(retry.status_code, 201)
            self.assertEqual(retry.json(), json.loads(committed[0][2]))
            self.assertEqual(inspect_db(self.path), committed)


        result = subprocess.check_output([sys.executable, "-B", str(Path(__file__).with_name("replay.py"))],
                                         text=True, encoding="utf-8")
        lost, retried, verdict = result.splitlines()
        self.assertEqual(json.loads(lost)["observed"], "timeout")
        self.assertEqual(json.loads(retried)["observed"], 201)
        self.assertEqual([json.loads(line)["count"] for line in (lost, retried)], [1, 1])
        self.assertEqual(verdict, "重放通过")

    def test_conflict(self):
        with TestClient(create_app(self.path)) as client:
            first = client.post("/bookings", headers=HEADERS, json=BODY)
            self.assertEqual(first.status_code, 201)
            before = inspect_db(self.path)
            self.assertEqual(client.post("/bookings", headers=HEADERS, json=OTHER).status_code, 409)
            self.assertEqual(inspect_db(self.path), before)
            repeat = client.post("/bookings", headers=HEADERS, json=BODY)
            self.assertEqual(repeat.json(), first.json())
