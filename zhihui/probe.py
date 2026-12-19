"""Check a running local deployment through its public HTTP routes."""
import argparse
import json
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8111)
    parser.add_argument("--require-http-tools", action="store_true")
    parser.add_argument("--require-adapter", action="store_true")
    args = parser.parse_args()

    def call(path, payload=None):
        req = Request(f"http://127.0.0.1:{args.port}/api/{path}",
                      data=None if payload is None else json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=90) as resp:
            return json.load(resp)

    health = call("health")
    print(health)
    if health.get("mode") != "LangGraph":
        raise RuntimeError("Wrong service, start zhihui.api:create_app")
    if args.require_http_tools and health.get("tools") != "HTTP":
        raise RuntimeError("HTTP tools not enabled")
    if args.require_adapter and health.get("planner") != "Qwen + LoRA":
        raise RuntimeError("Adapter not enabled")
    assert "DEMO-1002" in call("orders")["orders"]
    session = {}

    def check(status, **fields):
        row = call("chat", {**session, **fields})
        session["session_id"] = row["session_id"]
        print(row["tool"], row["status"])
        if row["status"] != status or len(row["trace"]) != 6:
            raise RuntimeError("Unexpected workflow outcome")
        return row

    check("clarify", message="查物流")
    assert check("ok", message="DEMO-1001")["tool"] == "tracking.get"
    preview = check("preview", message="申请退款 DEMO-1002")
    action = dict(action="confirm_refund", order_id=preview["order_id"],
                  confirmation_token=preview["confirmation_token"])
    check("confirmed", **action)
    check("invalid_confirmation", **action)
    check("recorded", message="退款进度 DEMO-1002")


if __name__ == "__main__":
    main()
