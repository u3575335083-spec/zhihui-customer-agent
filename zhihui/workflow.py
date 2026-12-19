"""Six-node conversation graph with a trusted rule boundary before tool dispatch."""
from pathlib import Path
import re
import secrets
import time
from typing import Literal, TypedDict
import unicodedata

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

from engine import LABELS, ORDER_ID, STAGES, TOOLS, Plan, Router, digest
from .storage import DIALOGUE, conversation, database
from .tools import registry


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(default_factory=lambda: secrets.token_urlsafe(24), pattern="^[a-zA-Z0-9_-]{16,80}$")
    message: str = Field(default="", max_length=800)
    order_id: str = Field(default="", pattern="^(DEMO-[0-9]{4})?$")
    confirmation_token: str = Field(default="", max_length=128)
    action: Literal["", "confirm_refund", "cancel_refund"] = ""

    @model_validator(mode="after")
    def valid_action(self):
        if self.action:
            if (self.message.strip() or "session_id" not in self.model_fields_set
                    or not self.order_id or not self.confirmation_token):
                raise ValueError("确认操作需原会话、订单和凭证，且不附带消息。")
        elif not self.message.strip() or self.order_id or self.confirmation_token:
            raise ValueError("普通请求请只发送消息和会话编号。")
        return self


class State(TypedDict, total=False):
    request: Request
    sid: str
    slots: dict
    proposal: dict
    plan: Plan
    source: str
    flow: dict
    check: str
    tool: str
    outcome: dict
    response: dict


class Workflow:
    def __init__(self, store, url="sqlite:///runtime/dialogue.db", planner=None, clock=time.time):
        if (url.startswith("sqlite:") and hasattr(store, "db")
                and str(store.db.url) == url):
            raise ValueError("SQLite requires separate STORE_URL and DIALOGUE_URL files.")
        self.store = store
        self.tools = registry(store)
        self.db = database(url, DIALOGUE)
        self.planner = planner
        self.clock = clock
        self.router = Router()
        self.flows = yaml.safe_load(Path(__file__).with_name("flows.yaml").read_text(encoding="utf-8"))
        for key, tool in TOOLS.items():
            if self.flows[key]["tool"] != tool:
                raise ValueError(f"Incorrect tool binding: {key}")
        for key in ("refund", "confirm"):
            if self.flows[key].get("reuse") or self.flows[key].get("slot") != "order_id":
                raise ValueError(f"Unsafe refund binding: {key}")
        graph = StateGraph(State)
        previous = START
        for node in (self.recognize, self.plan_task, self.validate, self.route, self.execute, self.reply):
            graph.add_node(node.__name__, node)
            graph.add_edge(previous, node.__name__)
            previous = node.__name__
        graph.add_edge(previous, END)
        self.graph = graph.compile()

    def close(self):
        self.db.dispose()
        if hasattr(self.store, 'db'):
            self.store.db.dispose()

    def chat(self, data: Request):
        sid = digest(data.session_id)
        # Never hold a DB row lock during a model forward pass. Only natural
        # language goes into Qwen, not action tokens or internal tool results.
        proposal = self.planner.predict(data.message) if self.planner and not data.action else {}
        ttl = self.router.rules["context_ttl_seconds"]
        with conversation(self.db, sid, int(self.clock()), ttl) as (slots, completed):
            result = self.graph.invoke(dict(request=data, slots=dict(slots), sid=sid, proposal=proposal))
            slots.update(result["slots"])
            completed.update(result["response"])
        return completed

    def recognize(self, state):
        data = state["request"]
        if data.action:
            return dict(plan=Plan("confirm" if data.action == "confirm_refund" else "cancel",
                                  data.order_id), source="按钮")
        # The shared router handles explicit IDs and unfinished slots. YAML
        # owns the separate decision to reuse an earlier completed order.
        plan = self.router.plan(data.message, {**state["slots"], "last_order": ""})
        proposal = state["proposal"]
        # Explicit tasks, refusal, known policy questions, ambiguous IDs and
        # active slot completion take precedence over a model guess.
        if (proposal and plan.intent == "knowledge"
                and not self.router.help.search(plan.topic, plan.detail)
                and not re.search("退款|退货|不退|取消|撤销", plan.topic)):
            intent = proposal["intent"]
            if proposal["score"] >= 0.55 and intent in {"tracking", "order", "refund_status", "hello"}:
                raw = unicodedata.normalize("NFKC", data.message).upper()
                return dict(plan=Plan(intent, next(iter(ORDER_ID.findall(raw)), "")), source="Qwen")
            if intent in {"refund", "uncertain"}:
                return dict(plan=Plan("uncertain"), source="需澄清")
        return dict(plan=plan, source="规则")

    def plan_task(self, state):
        plan = state["plan"]
        flow = self.flows[plan.intent]
        raw = unicodedata.normalize("NFKC", state["request"].message).upper()
        if flow.get("reuse") and not plan.oid and "DEMO" not in raw:
            plan = Plan(plan.intent, state["slots"].get("last_order", ""))
        return dict(flow=flow, plan=plan)

    def validate(self, state):
        plan, flow, req = state["plan"], state["flow"], state["request"]
        if plan.intent == "confirm" and req.action != "confirm_refund":
            raise ValueError("Confirmation requires explicit action.")
        if flow.get("slot") == "order_id" and not plan.oid:
            return dict(check="待补充订单号")
        if plan.intent in {"multiple", "uncertain"}:
            return dict(check="需澄清")
        return dict(check="通过")

    def route(self, state):
        flow, plan = state["flow"], state["plan"]
        if flow["kind"] == "dialogue" or state["check"] != "通过":
            return dict(tool="dialogue")
        if plan.intent == "cancel" and not state["request"].action:
            return dict(tool="preview.clear")
        return dict(tool=flow["tool"])

    def execute(self, state):
        req, plan, tool = state["request"], state["plan"], state["tool"]
        slots = dict(state["slots"])
        args = dict(sid=state["sid"], oid=plan.oid, token=req.confirmation_token)
        if tool in {"dialogue", "knowledge.search"}:
            self.tools["preview.clear"].invoke({"sid": state["sid"]})
        if tool == "dialogue":
            if state["check"] == "待补充订单号":
                slots.update(waiting=plan.intent, last_order="", topic="")
                outcome = dict(status="clarify", message=f"请提供要{LABELS[plan.intent]}的订单号，例如 DEMO-1001。")
            else:
                slots.update(waiting="", topic="")
                if plan.intent == "multiple":
                    slots["last_order"] = ""
                outcome = dict(status="ok" if plan.intent == "hello" else "clarify",
                               message=state["flow"]["answer"])
        elif tool == "knowledge.search":
            doc = self.router.help.search(plan.topic, plan.detail)
            slots["topic"] = doc["id"] if doc else ""
            # A read-only question can interrupt a pending read. Never resume
            # a suspended request to prepare a refund.
            if slots.get("waiting") == "refund":
                slots["waiting"] = ""
            if doc:
                outcome = dict(status="ok", message=doc["text"],
                               sources=[{k: doc[k] for k in ("id", "title", "text")}])
            else:
                outcome = dict(status="no_evidence", message="没有可靠资料，请换个问法或联系人工客服。")
        else:
            outcome = self.tools[tool].invoke(args)
            if outcome["status"] != "invalid_confirmation":
                slots.update(waiting="", topic="", last_order="" if outcome["status"] == "not_found" else plan.oid)
        return dict(slots=slots, outcome=outcome)

    def reply(self, state):
        plan, out = state["plan"], state["outcome"]
        guess = state["proposal"]
        origin = state["source"]
        if guess:
            origin = f"Qwen 候选 {LABELS[guess['intent']]} · {origin}"
        checks = state["check"]
        if out["status"] in {"invalid_confirmation", "ineligible"}:
            checks = "商城复核未通过"
        detail = [origin, LABELS[plan.intent] + " " + plan.oid, checks, state["tool"],
                  out["status"], "附带资料来源" if out.get("sources") else "返回对话消息"]
        response = dict(
            session_id=state["request"].session_id, intent=plan.intent, order_id=plan.oid,
            tool=state["tool"], requires_confirmation=out["status"] == "preview",
            trace=[{"stage": k, "detail": v} for k, v in zip(STAGES, detail)],
            model_plan=guess, decision_source=state["source"], **out,
        )
        response.setdefault("sources", [])
        return dict(response=response)
