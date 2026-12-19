"""Run with python -m unittest discover -s tests -v after installing requirements."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx
from sqlalchemy import func, select, update

from zhihui.api import create_app
from zhihui.data import HOLDOUT, LABELS, read_rows
from zhihui.evaluate import metrics
from zhihui.storage import orders, receipts, turns
from zhihui.store import Commerce
from zhihui.tools import create_tools_api
from zhihui.workflow import Request, Workflow


class Guess:
    name = "test"
    intent = "order"

    def predict(self, _):
        return {"intent": self.intent, "score": 0.98}


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(root.cleanup)
        self.store_url = "sqlite:///" + (Path(root.name) / "store.db").as_posix()
        self.dialogue_url = "sqlite:///" + (Path(root.name) / "dialogue.db").as_posix()
        self.sid = secrets.token_urlsafe(24)
        self.now = 1800000000
        self.store = Commerce(self.store_url, clock=lambda: self.now)
        self.flow = Workflow(self.store, self.dialogue_url, clock=lambda: self.now)
        self.addCleanup(self.flow.close)

    def ask(self, msg):
        result = self.flow.chat(Request(message=msg, session_id=self.sid))
        self.assertEqual(len(result["trace"]), 6)
        return result

    def preview(self):
        result = self.ask("申请退款 DEMO-1002")
        self.assertEqual(result["status"], "preview")
        return {k: result[k] for k in ("session_id", "order_id", "confirmation_token")}

    def confirm(self, data):
        return self.flow.chat(Request(action="confirm_refund", **data))["status"]

    def test_holdout_and_scoring(self):
        rows = read_rows()
        self.assertEqual(len(rows), 10_000)
        self.assertEqual(len(set(r["message"] for r in rows)), len(rows))
        self.assertFalse(set(HOLDOUT.values()) & {r["message"] for r in rows})
        self.assertEqual(set(HOLDOUT), set(LABELS))
        result = metrics(["hello", "refund"], ["refund", "refund"])
        self.assertEqual(result["refund_false_positives"], 1)
        self.assertAlmostEqual(result["macro_f1"], 1 / 3, places=5)

    def test_api_validation_and_privacy(self):
        with TestClient(create_app(self.flow)) as client:
            self.assertIn("DEMO-1001", client.get("/api/orders").json()["orders"])
            token = secrets.token_hex(8)
            result = client.post("/api/chat", json={"message": "查询", "confirmation_token": token})
            self.assertEqual(result.status_code, 422)
            self.assertNotIn(token, result.text)
            result = client.post("/api/chat", json={"message": "退款多久到账"})
            self.assertEqual(result.json()["sources"][0]["id"], "R01")
            self.assertEqual(result.headers["cache-control"], "no-store")

    def test_restart_interruption_and_expiry(self):
        self.assertEqual(self.ask("查物流")["status"], "clarify")
        self.ask("退款多久到账")
        self.flow.close()
        other = Workflow(Commerce(self.store_url), self.dialogue_url, clock=lambda: self.now)
        self.addCleanup(other.close)
        self.flow = other
        self.assertEqual(self.ask("DEMO-1001")["tool"], "tracking.get")
        self.assertEqual(self.ask("查订单")["order_id"], "DEMO-1001")
        self.now += 1800
        self.assertEqual(self.ask("查订单")["status"], "clarify")

    def test_never_resume_refund_after_policy_question(self):
        self.assertEqual(self.ask("申请退款")["status"], "clarify")
        self.ask("退款多久到账")
        self.assertEqual(self.ask("DEMO-1001")["tool"], "orders.get")
        self.assertEqual(self.ask("申请退款")["status"], "clarify")

    def test_planner_can_route_but_cannot_write(self):
        self.flow.planner = Guess()
        guessed = self.ask("这一笔算起来总共多少 DEMO-1001")
        self.assertEqual(guessed["decision_source"], "Qwen")
        self.assertEqual(guessed["tool"], "orders.get")
        self.flow.planner.intent = "refund"
        self.assertEqual(self.ask("请处理一下 DEMO-1001")["status"], "clarify")
        self.assertEqual(self.ask("不要退款，查物流 DEMO-1001")["tool"], "tracking.get")
        self.assertEqual(self.ask("退款多久到账")["tool"], "knowledge.search")
        self.assertEqual(self.ask("申请退款 DEMO-1003")["status"], "ineligible")

    def test_changed_price(self):
        proof = self.preview()
        with self.store.db.begin() as conn:
            conn.execute(update(orders).where(orders.c.oid == proof["order_id"]).values(price="65.00"))
        self.assertEqual(self.confirm(proof), "invalid_confirmation")

    def test_binding_expiry_cancellation(self):
        proof = self.preview()
        for changes in ({"session_id": secrets.token_urlsafe(24)}, {"order_id": "DEMO-1001"}):
            self.assertEqual(self.confirm({**proof, **changes}), "invalid_confirmation")
        self.now += 120
        self.assertEqual(self.confirm(proof), "invalid_confirmation")
        proof = self.preview()
        self.assertEqual(self.flow.chat(Request(action="cancel_refund", **proof))["status"], "cancelled")
        self.assertEqual(self.confirm(proof), "invalid_confirmation")

    def test_concurrent_confirm_once(self):
        proof = self.preview()
        with ThreadPoolExecutor(max_workers=3) as workers:
            replies = list(workers.map(self.confirm, [proof] * 3))
        self.assertEqual(replies.count("confirmed"), 1)
        self.assertEqual(replies.count("invalid_confirmation"), 2)
        with self.store.db.connect() as conn:
            self.assertEqual(conn.scalar(select(func.count()).select_from(receipts)), 1)

    def test_internal_service_access(self):
        key = secrets.token_hex(24)
        with patch.dict(os.environ, {"TOOLS_KEY": key, "STORE_URL": self.store_url}):
            with TestClient(create_tools_api()) as client:
                body = {"sid": "a" * 64, "oid": "DEMO-1001"}
                headers = {"X-Tools-Key": key}
                self.assertEqual(client.post("/tools/orders.get", json=body).status_code, 403)
                self.assertEqual(client.post("/tools/other", json=body, headers=headers).status_code, 404)
                response = client.post("/tools/orders.get", json=body, headers=headers)
                self.assertIn("随行杯", response.json()["message"])

    def test_tool_failure_does_not_advance_session(self):
        self.ask("查物流")
        with TestClient(create_app(self.flow)) as client:
            with patch.object(self.store, "call", side_effect=httpx.ReadTimeout("offline")):
                r = client.post("/api/chat", json={"message": "DEMO-1001", "session_id": self.sid})
                self.assertEqual(r.status_code, 503)
            self.assertEqual(self.ask("DEMO-1001")["tool"], "tracking.get")
        with self.flow.db.connect() as conn:
            self.assertEqual(conn.scalar(select(func.count()).select_from(turns)), 2)
