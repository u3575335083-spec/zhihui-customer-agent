"""Offline tests, including real SQLite transactions and an in-memory HTTP transport."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest

from app import Handler
from engine import Agent, STAGES


class AgentTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / "test.sqlite3"
        self.now = 1_800_000_000
        self.agent = Agent(self.db, clock=lambda: self.now)

    def ask(self, question, sid="reader"):
        reply = self.agent.chat({"session_id": sid, "message": question})
        self.assertEqual(tuple(s["stage"] for s in reply["trace"]), STAGES)
        return reply

    def preview(self, oid="DEMO-1001"):
        reply = self.ask("请帮我申请退款 " + oid)
        self.assertEqual(reply["status"], "preview")
        self.assertTrue(reply["requires_confirmation"])
        return {key: reply[key] for key in ("session_id", "order_id", "confirmation_token")}

    def confirm(self, proof, **edits):
        return self.agent.chat({**proof, "action": "confirm_refund", **edits})

    def test_status_and_context(self):
        self.assertEqual(self.ask("查询订单")["status"], "clarify")
        self.assertIn("随行杯", self.ask("demo-1001")["message"])
        self.assertIn("转运站", self.ask("查物流")["message"])
        self.assertEqual(self.ask("查物流", "fresh")["status"], "clarify")
        self.assertEqual(self.ask("查 DEMO-9999")["status"], "not_found")

    def test_state_survives_new_agent_and_expires(self):
        self.ask("查物流")
        self.agent = Agent(self.db, clock=lambda: self.now)
        self.assertEqual(self.ask("订单号是DEMO-1001")["intent"], "tracking")
        self.now += 1800
        self.assertEqual(self.ask("物流到哪了")["status"], "clarify")

    def test_rules_and_followup_have_citations(self):
        for q, source in [
            ("DEMO-1001 退款多久能到账", "R01"), ("退款申请怎么操作", "R02"),
            ("那多久能到账？", "R01"), ("优惠券能叠加吗", "C01"), ("发票怎么开", "I01"),
            ("预售多久发货", "S01"), ("保修怎么办", "W01"),
        ]:
            with self.subTest(q=q):
                reply = self.ask(q)
                self.assertEqual(reply["intent"], "knowledge")
                self.assertEqual(reply["sources"][0]["id"], source)
                self.assertFalse(reply["requires_confirmation"])
        self.assertEqual(self.ask("蓝色星球的公转周期")["status"], "no_evidence")

    def test_questions_and_negations_never_preview(self):
        for question in [
            "不要退款", "请取消退款", "先不申请退款", "我不想退货", "别帮我退款",
            "不用退款，帮我查物流", "申请退款可以吗", "退款进度", "退款申请成功了吗",
            "我不确定要不要退款", "我只是问问能不能退款", "退款多久能到账", "怎么退款",
        ]:
            with self.subTest(question=question):
                proof = self.preview()
                answer = self.ask("DEMO-1001 " + question)
                self.assertNotIn(answer["status"], ("preview", "confirmed"))
                self.assertEqual(self.confirm(proof)["status"], "invalid_confirmation")

    def test_require_explicit_order_for_refund(self):
        self.ask("查物流 DEMO-1001")
        self.assertEqual(self.ask("申请退款")["status"], "clarify")
        self.assertEqual(self.ask("DEMO-1002")["status"], "preview")
        self.assertEqual(self.ask("DEMO-1001 和 DEMO-1002 退款")["status"], "clarify")
        self.assertEqual(self.ask("DEMO-1003退款")["status"], "ineligible")

    def test_confirmation_is_bound(self):
        proof = self.preview()
        for edit in ({"session_id": "other"}, {"order_id": "DEMO-1002"},
                     {"confirmation_token": "invalid"}):
            self.assertEqual(self.confirm(proof, **edit)["status"], "invalid_confirmation")
        reply = self.confirm(proof)
        self.assertEqual(reply["status"], "confirmed")
        self.assertEqual(self.ask("DEMO-1001 退款进度")["receipt"], reply["receipt"])
        self.assertEqual(self.confirm(proof)["status"], "invalid_confirmation")
        retry = self.ask("申请退款 DEMO-1001")
        self.assertEqual(retry["receipt"], reply["receipt"])
        self.assertFalse(retry["requires_confirmation"])

    def test_expiration_and_replacement(self):
        old = self.preview()
        new = self.preview()
        self.assertNotEqual(new["confirmation_token"], old["confirmation_token"])
        self.assertEqual(self.confirm(old)["status"], "invalid_confirmation")
        self.now += 120
        self.assertEqual(self.confirm(new)["status"], "invalid_confirmation")

    def test_cancel_and_text_cannot_confirm(self):
        proof = self.preview()
        cancelled = self.confirm(proof, action="cancel_refund")
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(self.confirm(proof)["status"], "invalid_confirmation")
        fresh = self.preview()
        self.assertNotEqual(self.ask("我确认")["status"], "confirmed")
        self.assertEqual(self.confirm(fresh)["status"], "invalid_confirmation")

    def test_concurrent_confirmation_records_one_receipt(self):
        proof = self.preview()
        with ThreadPoolExecutor(max_workers=4) as pool:
            replies = list(pool.map(self.confirm, [proof] * 4))
        self.assertEqual(sum(r["status"] == "confirmed" for r in replies), 1)
        with sqlite3.connect(self.db) as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM receipts").fetchone()[0], 1)
        conn.close()

    def test_price_and_eligibility_checked_again(self):
        proof = self.preview()
        self.agent.orders["DEMO-1001"]["price"] = "99.00"
        self.assertEqual(self.confirm(proof)["status"], "invalid_confirmation")
        proof = self.preview()
        self.agent.orders["DEMO-1001"]["eligible"] = False
        self.assertEqual(self.confirm(proof)["status"], "ineligible")

    def test_malformed_actions_are_rejected(self):
        for data in ([], {}, {"message": "x" * 801}, {"action": "refund"}, {"action": "confirm_refund"},
                     {"session_id": "x", "action": "confirm_refund", "message": "ok"},
                     {"session_id": None, "message": "hi"}, {"message": "hi", "confirmation_token": "x"}):
            with self.assertRaises(ValueError):
                self.agent.chat(data)

    def http(self, path, body=None):
        method = "GET" if body is None else "POST"
        request = f"{method} {path} HTTP/1.0\r\n"
        if body is not None:
            request += f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
        incoming = BytesIO((request + "\r\n").encode() + (body or b""))
        outgoing = BytesIO()
        fake = SimpleNamespace(makefile=lambda *args: incoming, sendall=outgoing.write)
        Handler(fake, ("127.0.0.1", 0), SimpleNamespace(agent=self.agent))
        head, data = outgoing.getvalue().split(b"\r\n\r\n", 1)
        return int(head.split()[1]), data

    def test_http_endpoints(self):
        for path in ("/", "/app.js", "/app.css", "/api/orders", "/api/health"):
            self.assertEqual(self.http(path)[0], 200)
        self.assertEqual(self.http("/runtime/state.sqlite3")[0], 404)
        self.assertEqual(self.http("/api/chat", b"[")[0], 400)
        code, body = self.http("/api/chat", json.dumps({"message": "查物流 DEMO-1001"}).encode())
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["intent"], "tracking")


if __name__ == "__main__":
    unittest.main()
