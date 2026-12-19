"""Exercise loaded Qwen + LoRA via real FastAPI routes and fresh demo sessions."""
import json
import os
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from .api import create_app


def main():
    if not os.getenv("QWEN_ADAPTER") or not os.getenv("QWEN_MODEL"):
        raise SystemExit("Set QWEN_MODEL and QWEN_ADAPTER before verification.")
    with tempfile.TemporaryDirectory() as temp:
        for key, filename in [("STORE_URL", "store"), ("DIALOGUE_URL", "dialogue")]:
            os.environ.setdefault(key, "sqlite:///" + (Path(temp) / filename).as_posix())
        app = create_app()
        try:
            with TestClient(app) as client:
                print(client.get("/api/health").json(), flush=True)
                assert "DEMO-1001" in client.get("/api/orders").json()["orders"]
                session = {}

                def send(**values):
                    result = client.post("/api/chat", json={**session, **values})
                    result.raise_for_status()
                    row = result.json()
                    session["session_id"] = row["session_id"]
                    summary = {k: row[k] for k in ("model_plan", "decision_source", "tool", "status")}
                    print(json.dumps(summary, ensure_ascii=False), flush=True)
                    assert len(row["trace"]) == 6
                    if values.get("message"):
                        assert row["model_plan"]["command"]["task"] in "ABCDEFG"
                    return row

                assert send(message="查物流")["status"] == "clarify"
                assert send(message="DEMO-1001")["tool"] == "tracking.get"
                assert send(message="退款多久到账")["sources"][0]["id"] == "R01"
                row = send(message="申请退款 DEMO-1002")
                assert row["status"] == "preview"
                args = dict(action="confirm_refund", confirmation_token=row["confirmation_token"],
                            order_id=row["order_id"])
                assert send(**args)["status"] == "confirmed"
                assert send(**args)["status"] == "invalid_confirmation"
        finally:
            app.state.workflow.close()


if __name__ == "__main__":
    main()
