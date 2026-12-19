"""The same tool contract works in-process or over an internal HTTP network."""
from contextlib import asynccontextmanager
import os
import secrets
from typing import Annotated

import httpx
from fastapi import FastAPI, Header, HTTPException
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from .store import METHODS, Commerce


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sid: str = Field(pattern="^[a-f0-9]{64}$")
    oid: str = Field(default="", pattern="^(DEMO-[0-9]{4})?$")
    token: str = Field(default="", max_length=128)


def internal_key():
    value = os.getenv("TOOLS_KEY", "")
    if len(value) < 24 or not value.isascii() or not value.isprintable() or " " in value:
        raise RuntimeError("Configure TOOLS_KEY with at least 24 random ASCII characters.")
    return value


def create_tools_api():
    key = internal_key()
    store = Commerce(os.getenv("STORE_URL", "sqlite:///runtime/commerce.db"))

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            store.db.dispose()

    app = FastAPI(title="智汇 · 内部商城工具", docs_url=None, redoc_url=None,
                  openapi_url=None, lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.post("/tools/{method}")
    def execute(method: str, body: Arguments, x_tools_key: Annotated[str, Header()] = ""):
        if not x_tools_key.isascii() or not secrets.compare_digest(key, x_tools_key):
            raise HTTPException(status_code=403)
        if method not in METHODS:
            raise HTTPException(status_code=404)
        return store.call(method, **body.model_dump())

    return app


class Remote:
    def __init__(self, endpoint):
        self.endpoint = endpoint.rstrip("/")
        self.key = internal_key()

    def call(self, method, **kwargs):
        with httpx.Client(timeout=8, trust_env=False) as client:
            reply = client.post(f"{self.endpoint}/tools/{method}",
                                json=kwargs, headers={"X-Tools-Key": self.key})
            reply.raise_for_status()
            return reply.json()


def registry(store):
    def make_tool(name):
        def run(sid: str, oid: str = "", token: str = "") -> dict:
            return store.call(name, sid=sid, oid=oid, token=token)

        return StructuredTool.from_function(
            run, name=name, description=f"Synthetic commerce operation {name}",
            args_schema=Arguments,
        )
    return {name: make_tool(name) for name in sorted(METHODS)}
