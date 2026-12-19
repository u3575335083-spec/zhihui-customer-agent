"""Commerce tools. All writes are to a synthetic ledger, never a payment system."""
import json
import secrets
import time

from sqlalchemy import select, update

from engine import BASE, digest
from .storage import STORE, database, ensure, orders, pending, receipts

RULES = json.loads((BASE / "rules.json").read_text(encoding="utf-8"))
METHODS = {"orders.get", "tracking.get", "refund.preview", "refund.confirm", "refund.cancel",
           "refund.status", "preview.clear", "catalog"}


class Commerce:
    def __init__(self, url="sqlite:///runtime/commerce.db", clock=time.time):
        self.db = database(url, STORE)
        self.clock = clock
        with self.db.begin() as conn:
            for oid, order in RULES["orders"].items():
                ensure(conn, orders, oid=oid, **order)

    def call(self, method, sid, oid="", token=""):
        if method not in METHODS:
            raise ValueError("Unknown tool")
        with self.db.begin() as conn:
            if method == "catalog":
                return {r.oid: dict(product=r.product, price=r.price, state=r.state)
                        for r in conn.execute(select(orders).order_by(orders.c.oid))}
            ensure(conn, pending, sid=sid, expires=0)
            where = pending.c.sid == sid
            preview = conn.execute(select(pending).where(where).with_for_update()).one()
            now = int(self.clock())
            if method in {"refund.confirm", "refund.cancel"}:
                if (not token or preview.expires <= now or preview.oid != oid
                        or not secrets.compare_digest(preview.digest or "", digest(token))):
                    return dict(status="invalid_confirmation", message="凭证无效、已过期或已使用，请重新申请。")
            # Invalidate in the same transaction as the action. Invalid tokens
            # above cannot invalidate another user's current preview.
            conn.execute(update(pending).where(where).values(expires=0, digest=None))
            if method in {"preview.clear", "refund.cancel"}:
                return dict(status="cancelled", message="当前预览已关闭，已提交的记录不受影响。")
            order = conn.execute(select(orders).where(orders.c.oid == oid).with_for_update()).first()
            if not order:
                return dict(status="not_found", message="未找到这个演示订单，请核对单号。")
            title = f"{oid} · {order.product}"
            if method == "orders.get":
                return dict(status="ok", message=f"{title}，{order.state}，实付 ¥{order.price}。")
            if method == "tracking.get":
                return dict(status="ok", message=f"{title}，{order.state}。{order.tracking}")
            record = conn.execute(select(receipts).where(
                receipts.c.sid == sid, receipts.c.oid == oid
            )).first()
            if record:
                return dict(status="recorded", message=f"已有模拟申请 {record.ref}，不会重复提交。", receipt=record.ref)
            if method == "refund.status":
                return dict(status="ok", message="本会话尚未提交该订单的模拟退款。")
            if not order.eligible:
                return dict(status="ineligible", message=order.reason or "当前订单不符合条件。")
            if method == "refund.confirm":
                if preview.amount != order.price:
                    return dict(status="invalid_confirmation", message="金额已变更，请重新申请。")
                ref = "SIM-" + secrets.token_hex(8).upper()
                conn.execute(receipts.insert().values(
                    sid=sid, oid=oid, ref=ref, amount=order.price, created=now,
                ))
                return dict(status="confirmed", message=f"{title}，已记录模拟申请 {ref}，无真实交易。", receipt=ref)
            if method != "refund.preview":
                raise ValueError("Invalid operation")
            proof = secrets.token_urlsafe(32)
            expires = now + RULES["preview_ttl_seconds"]
            conn.execute(update(pending).where(where).values(
                oid=oid, amount=order.price, expires=expires, digest=digest(proof),
            ))
            return dict(status="preview", message=f"{title}，模拟退款 ¥{order.price}，请核对后确认或取消。",
                        amount=order.price, confirmation_token=proof, expires_at=expires)
