"""Dialogue state, explicit planning and a session-scoped simulated refund ledger."""

from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import secrets
import sqlite3
import time
import unicodedata

from retrieval import HelpCenter

BASE = Path(__file__).resolve().parent
ORDER_ID = re.compile(r"(?<![A-Z0-9])DEMO-\d{4}(?![A-Z0-9])", re.ASCII)
STAGES = ("意图识别", "任务规划", "规则校验", "工具路由", "业务执行", "生成回复")
LABELS = {
    "order": "查询订单", "tracking": "查询物流", "refund": "申请模拟退款",
    "refund_status": "查询模拟退款", "knowledge": "知识问答",
    "confirm": "确认模拟退款", "cancel": "取消预览", "multiple": "多个订单",
    "uncertain": "核实退款意图", "hello": "问候",
}
TOOLS = {
    "order": "orders.get", "tracking": "tracking.get", "refund": "refund.preview",
    "refund_status": "refund.status", "confirm": "refund.confirm",
    "cancel": "refund.cancel", "knowledge": "knowledge.search",
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
    sid TEXT PRIMARY KEY, updated INTEGER, last_order TEXT, waiting TEXT, topic TEXT
);
CREATE TABLE IF NOT EXISTS previews(
    sid TEXT PRIMARY KEY, oid TEXT, digest TEXT UNIQUE, expires INTEGER, amount TEXT
);
CREATE TABLE IF NOT EXISTS receipts(
    sid TEXT, oid TEXT, ref TEXT UNIQUE, created INTEGER, PRIMARY KEY (sid, oid)
);
"""


def digest(token):
    return sha256(token.encode("utf-8")).hexdigest()


@dataclass
class Plan:
    intent: str
    oid: str = ""
    topic: str = ""
    detail: str = ""


class Router:
    """Stateless routing used by both the standard-library and LangGraph servers."""

    def __init__(self, rules_path=BASE / "rules.json"):
        self.rules = json.loads(Path(rules_path).read_text(encoding="utf-8"))
        self.routes = {k: re.compile(v) for k, v in self.rules["routes"].items()}
        self.orders = self.rules["orders"]
        self.help = HelpCenter(json.loads((BASE / "knowledge.json").read_text(encoding="utf-8")))

    def plan(self, message, state):
        text = unicodedata.normalize("NFKC", message).upper()
        ids = list(dict.fromkeys(ORDER_ID.findall(text)))
        if len(ids) > 1:
            return Plan("multiple")
        oid = ids[0] if ids else ""
        query = re.sub(r"[\s，,。!！、:：]", "", ORDER_ID.sub("", text))
        if oid and state.get("waiting") and query in ("订单", "单号", "订单号", "是", "单号是", "订单号是"):
            return Plan(state["waiting"], oid, detail="补充订单号")
        if not query and oid:
            return Plan(state.get("waiting") or "order", oid, detail="补充订单号")
        if query in ("你好", "您好", "HI", "HELLO", "在吗", "在吗?"):
            return Plan("hello")

        def has(name):
            return self.routes[name].search(query)

        previous = state.get("last_order", "") if "DEMO" not in query else ""
        if query in ("取消", "算了", "取消申请", "不要了", "撤销", "不退了", "取消预览"):
            return Plan("cancel", oid)
        if "退款" in query or "退货" in query or "不退" in query:
            if has("refund_negative") and not has("refund_question"):
                if has("tracking"):
                    return Plan("tracking", oid or previous)
                return Plan("cancel", oid)
            if re.search("退款(申请)?(状态|进度|记录|成功)|退款了吗|退了吗", query):
                return Plan("refund_status", oid or previous)
            if has("refund_question") or has("faq_first"):
                if re.search("到账|到帐|多久|几天|退回|什么时候|何时|多长", query) and not has("faq_first"):
                    query += "退款到账"
                return Plan("knowledge", topic=query)
            # A standalone, affirmative request can only prepare a preview.
            if self.routes["refund_request"].fullmatch(query):
                return Plan("refund", oid)
            return Plan("uncertain", oid)
        if has("faq_first"):
            return Plan("knowledge", topic=query)
        if state.get("topic") in ("R01", "R02") and re.search("多久|到账|退回|几天", query):
            return Plan("knowledge", topic=query + "退款到账")
        if has("tracking"):
            return Plan("tracking", oid or previous)
        if has("order") or (oid and re.search("订单|状态|查询|查一下|详情|^查$|^查查$|^查下$", query)):
            return Plan("order", oid or previous)
        return Plan("knowledge", topic=query, detail=state.get("topic", "") if has("followup") else "")


class Agent(Router):
    def __init__(self, db_path, *, clock=time.time, rules_path=BASE / "rules.json"):
        super().__init__(rules_path)
        self.db = Path(db_path)
        self.db.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        with closing(sqlite3.connect(self.db)) as conn:
            conn.executescript(SCHEMA)

    def chat(self, data):
        if not isinstance(data, dict):
            raise ValueError("请求须为 JSON 对象。")
        sid = data.get("session_id", secrets.token_urlsafe(18))
        if not isinstance(sid, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", sid):
            raise ValueError("session_id 仅支持字母、数字、下划线与短横线，最长 80 位。")
        message, action = data.get("message", ""), data.get("action", "")
        if not isinstance(message, str) or len(message) > 800:
            raise ValueError("消息须为不超过 800 字的文本。")
        if action not in ("", "confirm_refund", "cancel_refund"):
            raise ValueError("操作无效。")
        if action:
            if message.strip() or "session_id" not in data:
                raise ValueError("确认或取消请求需要原会话，且不能同时提交消息。")
            oid, token = data.get("order_id"), data.get("confirmation_token")
            if not isinstance(oid, str) or not ORDER_ID.fullmatch(oid):
                raise ValueError("请提供原预览中的订单号。")
            if not isinstance(token, str) or not 1 <= len(token) <= 128:
                raise ValueError("请提供原预览中的确认凭证。")
        elif not message.strip() or "confirmation_token" in data:
            raise ValueError("请输入问题。提交确认凭证时需要明确指定操作。")

        # Serialize each read/validate/write sequence, including across HTTP worker threads.
        with closing(sqlite3.connect(self.db, timeout=5)) as conn, conn:
            conn.row_factory = sqlite3.Row
            conn.execute("BEGIN IMMEDIATE")
            now = int(self.clock())
            conn.execute("DELETE FROM previews WHERE expires<=?", (now,))
            conn.execute("DELETE FROM sessions WHERE updated<=?", (now - self.rules["context_ttl_seconds"],))
            old = conn.execute("SELECT * FROM sessions WHERE sid=?", (sid,)).fetchone()
            state = dict(old) if old else {}
            if action:
                intent = "confirm" if action == "confirm_refund" else "cancel"
                plan = Plan(intent, oid)
            else:
                plan = self.plan(message, state)
            return self.execute(conn, sid, plan, state, now, token if action else "")

    def execute(self, db, sid, plan, state, now, token):
        intent, oid = plan.intent, plan.oid
        old_order = state.get("last_order", "")
        order = self.orders.get(oid)
        task = ("补充单号" if plan.detail == "补充订单号" else LABELS[intent]) + (f" · {oid}" if oid else "")
        pending = db.execute("SELECT * FROM previews WHERE sid=?", (sid,)).fetchone()

        def finish(message, status="ok", *, tool=None, check="通过", result="已完成",
                   sources=None, waiting="", topic="", keep_state=False, **extra):
            if not keep_state:
                current = oid if order else ("" if waiting or oid or intent == "multiple" else old_order)
                db.execute("INSERT OR REPLACE INTO sessions VALUES(?,?,?,?,?)",
                           (sid, now, current, waiting, topic))
            tool_name = tool or TOOLS.get(intent, "dialogue")
            values = [LABELS[intent], task if not waiting else "补充订单号",
                      check, tool_name, result, "附带资料来源" if sources else "返回对话消息"]
            return {
                "session_id": sid, "message": message, "intent": intent, "order_id": oid,
                "status": status, "tool": tool_name, "sources": sources or [],
                "requires_confirmation": status == "preview",
                "trace": [{"stage": k, "detail": v} for k, v in zip(STAGES, values)],
                **extra,
            }

        if token:
            if not pending or pending["oid"] != oid or not secrets.compare_digest(pending["digest"], digest(token)):
                return finish("凭证已过期、已使用或与本次会话和订单不匹配。请重新申请预览。",
                              "invalid_confirmation", tool="dialogue", check="凭证未通过",
                              result="未提交", keep_state=True)
        # An ordinary new message supersedes the previous preview, including a change of mind.
        db.execute("DELETE FROM previews WHERE sid=?", (sid,))
        if intent == "cancel":
            msg = "已取消待确认的模拟退款。" if pending else "当前没有待确认的模拟退款。"
            return finish(msg + "已记录的模拟申请不受影响。", "cancelled", result="未提交新申请")
        if intent == "hello":
            return finish("你好！我能查订单、查物流、解释售后规则，也能演示退款确认流程。")
        if intent == "multiple":
            return finish("一次只能处理一个演示订单。请重新输入一个订单号和要办理的事项。",
                          "clarify", check="多个订单", result="等待选择")
        if intent == "uncertain":
            return finish("想了解退款规则，还是体验模拟退款？请说“退款多久到账”或“申请退款 DEMO-1001”。",
                          "clarify", check="意图不明确", result="等待澄清")
        if intent == "knowledge":
            doc = self.help.search(plan.topic, plan.detail)
            if not doc:
                return finish("这条问题暂无可靠的示例资料。可以询问优惠券、发货、退款或发票规则。",
                              "no_evidence", result="未找到相关资料")
            source = {k: doc[k] for k in ("id", "title", "text")}
            return finish(doc["text"], sources=[source], topic=doc["id"], result="命中 " + doc["id"])
        if not oid:
            return finish(f"请提供要{LABELS[intent]}的订单号，例如 DEMO-1001。也可点选演示订单。",
                          "clarify", tool="dialogue", waiting=intent, check="缺少订单号", result="等待补充")
        if not order:
            return finish("没有找到这个演示订单。请核对单号后重试。", "not_found",
                          tool="orders.get", check="未知订单", result="无匹配订单")

        title = f"{oid} · {order['product']}"
        amount = order["price"]
        if intent == "tracking":
            return finish(f"{title}\n{order['state']}。{order['tracking']}", result=order["state"])
        if intent == "order":
            return finish(f"{title}\n订单状态为{order['state']}，实付 ¥{amount}。可以继续问“物流到哪了”。",
                          result=order["state"])
        receipt = db.execute("SELECT ref FROM receipts WHERE sid=? AND oid=?", (sid, oid)).fetchone()
        if receipt:
            return finish(f"{title}\n本会话已有模拟记录 {receipt['ref']}，不会重复提交。未发生真实交易。",
                          "recorded", result="复用已有记录", receipt=receipt["ref"])
        if intent == "refund_status":
            return finish(f"{title}\n本会话还没有已提交的模拟退款记录。", result="未曾提交")
        if not order["eligible"]:
            return finish(f"{title}\n{order.get('reason', '当前订单不符合自助退款条件。')}", "ineligible", check="不符合条件", result="未提交")
        if intent == "confirm":
            if not token or pending["amount"] != amount:
                return finish("订单金额已变更，请重新预览。", "invalid_confirmation",
                              check="金额有变", result="未提交")
            ref = "SIM-" + secrets.token_hex(5).upper()
            db.execute("INSERT INTO receipts VALUES(?,?,?,?)", (sid, oid, ref, now))
            return finish(f"{title}\n已记录模拟退款申请 ¥{amount}，编号 {ref}。没有扣款或真实退款。",
                          "confirmed", check="会话、单号、凭证与金额一致", result="仅写入本地", receipt=ref)
        if intent != "refund":
            raise RuntimeError("Unknown workflow")
        ttl = self.rules["preview_ttl_seconds"]
        proof = secrets.token_urlsafe(32)
        db.execute("INSERT INTO previews VALUES(?,?,?,?,?)", (sid, oid, digest(proof), now + ttl, amount))
        return finish(f"{title}\n模拟退款金额 ¥{amount}。请在 {ttl} 秒内确认或取消。发送其他消息会使本次预览失效。",
                      "preview", result="等待确认", confirmation_token=proof, expires_at=now + ttl,
                      amount=amount)
