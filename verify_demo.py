"""Exercise the running HTTP API with isolated synthetic data. No external services."""
import json
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(actual, expected):
    if actual != expected:
        raise AssertionError(f"Expected {expected!r}, got {actual!r}")


@contextmanager
def server():
    with tempfile.TemporaryDirectory() as storage:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        args = [sys.executable, "-B", "-X", "utf8", "app.py", "--port", str(port)]
        args.extend(["--db", str(Path(storage) / "demo.sqlite3")])
        with subprocess.Popen(args, cwd=ROOT, stdout=subprocess.DEVNULL) as proc:
            def request(path, payload=None):
                conn = HTTPConnection("127.0.0.1", port, timeout=6)
                try:
                    if payload is None:
                        conn.request("GET", path)
                    else:
                        conn.request("POST", path, json.dumps(payload).encode("utf-8"),
                                     {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    body = response.read().decode("utf-8")
                    if response.status != 200:
                        raise RuntimeError(f"{path} returned {response.status}: {body[:160]}")
                    return body if path == "/" else json.loads(body)
                finally:
                    conn.close()

            try:
                for _ in range(100):
                    if proc.poll() is not None:
                        raise RuntimeError("Local server stopped during startup")
                    try:
                        require(request("/api/health")["ok"], True)
                        break
                    except ConnectionError:
                        time.sleep(0.05)
                else:
                    raise TimeoutError("Server did not start in time")
                require("<html" in request("/").lower(), True)
                yield request
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=8)


def verify(call):
    def say(message, session="demo-a"):
        return call("/api/chat", {"message": message, "session_id": session})

    policy = say("DEMO-1001 退款多久能到账？")
    require(bool(policy.get("requires_confirmation")), False)
    require(bool(say("不要退款，先查 DEMO-1001 物流").get("requires_confirmation")), False)
    require(say("我要退款", "demo-b")["status"], "clarify")
    quote = say("DEMO-1001", "demo-b")
    require(quote["status"], "preview")
    require(len(quote["trace"]), 6)
    payload = {"session_id": "demo-b", "order_id": "DEMO-1001", "action": "confirm_refund",
               "confirmation_token": quote["confirmation_token"]}
    require(call("/api/chat", dict(payload, session_id="demo-c"))["status"], "invalid_confirmation")
    require(call("/api/chat", payload)["status"], "confirmed")
    require(call("/api/chat", payload)["status"], "invalid_confirmation")
    require(say("申请退款 DEMO-1001", "demo-b")["status"], "recorded")
    require(say("申请退款 DEMO-1003")["status"], "ineligible")
    print("Policy, negation, missing fields, session isolation, single-use confirmation and receipts passed.")


if __name__ == "__main__":
    with server() as client:
        verify(client)
    print("OK — isolated HTTP demo passed.")
