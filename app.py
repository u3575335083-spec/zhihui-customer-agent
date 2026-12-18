"""Loopback-only, dependency-free web server for the customer support demo."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit

from engine import Agent

BASE = Path(__file__).resolve().parent
ASSETS = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/app.css": ("app.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}


class Handler(BaseHTTPRequestHandler):
    server_version = "Zhihui/1.0"

    def respond(self, status, body, mime="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/health":
            return self.respond(200, {"ok": True, "mode": "offline_demo", "transactions": False})
        if path == "/api/orders":
            fields = ("product", "price", "state")
            orders = {k: {f: row[f] for f in fields} for k, row in self.server.agent.orders.items()}
            return self.respond(200, {"orders": orders})
        if path in ASSETS:
            filename, mime = ASSETS[path]
            return self.respond(200, (BASE / filename).read_bytes(), mime)
        self.respond(404, {"error": "没有这个资源。"})

    def do_POST(self):
        if self.path != "/api/chat":
            return self.respond(404, {"error": "没有这个接口。"})
        if self.headers.get_content_type() != "application/json":
            return self.respond(415, {"error": "请求类型须为 application/json。"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16384:
                return self.respond(413, {"error": "请求体须为 1 至 16384 字节。"})
            data = json.loads(self.rfile.read(size).decode("utf-8"))
            result = self.server.agent.chat(data)
        except (UnicodeError, json.JSONDecodeError, RecursionError):
            return self.respond(400, {"error": "请检查 JSON 和 UTF-8 编码。"})
        except ValueError as exc:
            return self.respond(400, {"error": str(exc)})
        except Exception:
            return self.respond(500, {"error": "本地服务处理失败，请检查运行目录。"})
        self.respond(200, result)

    def log_message(self, *args):
        pass


def make_server(port=8011, db_path=BASE / "runtime" / "state.sqlite3"):
    agent = Agent(db_path)
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.agent = agent
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--db", type=Path, default=BASE / "runtime" / "state.sqlite3")
    args = parser.parse_args()
    with make_server(args.port, args.db) as server:
        print(f"Zhihui demo: http://127.0.0.1:{server.server_port}  [Ctrl+C to stop]", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
