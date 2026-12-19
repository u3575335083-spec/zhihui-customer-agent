"""Launch both FastAPI applications on ephemeral loopback ports with separate DBs."""
from contextlib import contextmanager
import os
from pathlib import Path
import secrets
import socket
import sys
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

import uvicorn

from zhihui.api import create_app
from zhihui.probe import main as probe
from zhihui.tools import create_tools_api


@contextmanager
def localhost(app):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        config = uvicorn.Config(app, log_level="error", ws="none")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 15
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Server startup failed")
                time.sleep(0.02)
            yield port
        finally:
            server.should_exit = True
            thread.join(timeout=15)


class DualServiceTest(unittest.TestCase):
    def test_http_tools(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp, patch.dict(os.environ, {
            "TOOLS_KEY": secrets.token_hex(24),
            "STORE_URL": "sqlite:///" + (Path(tmp) / "commerce.db").as_posix(),
            "DIALOGUE_URL": "sqlite:///" + (Path(tmp) / "dialogue.db").as_posix(),
            "QWEN_MODEL": "", "QWEN_ADAPTER": "", "NO_PROXY": "127.0.0.1",
        }):
            with localhost(create_tools_api()) as port:
                os.environ["TOOLS_ENDPOINT"] = f"http://127.0.0.1:{port}"
                app = create_app()
                try:
                    with localhost(app) as public, patch.object(sys, "argv", [
                        "probe", "--port", str(public), "--require-http-tools"
                    ]):
                        probe()
                finally:
                    app.state.workflow.close()
