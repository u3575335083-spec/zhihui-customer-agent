"""FastAPI application factory. No model download when QWEN_MODEL is unset."""
import os

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
import httpx

from engine import BASE
from .store import Commerce
from .tools import Remote
from .workflow import Request, Workflow


def get_planner():
    model, adapter = os.getenv("QWEN_MODEL"), os.getenv("QWEN_ADAPTER")
    if not model:
        if adapter:
            raise RuntimeError("QWEN_ADAPTER requires QWEN_MODEL.")
        return None
    import torch
    from .qwen import QwenPlanner

    torch.set_num_threads(int(os.getenv("QWEN_THREADS", "4")))
    return QwenPlanner(model, adapter, os.getenv("QWEN_DEVICE", "auto"),
                       os.getenv("QWEN_4BIT") == "1")


def create_app(workflow=None):
    remote = os.getenv("TOOLS_ENDPOINT")
    if workflow is None:
        planner = get_planner()
        store = Remote(remote) if remote else Commerce(os.getenv("STORE_URL", "sqlite:///runtime/commerce.db"))
        workflow = Workflow(store, os.getenv("DIALOGUE_URL", "sqlite:///runtime/dialogue.db"), planner)
    app = FastAPI(title="智汇客服 Agent")
    app.state.workflow = workflow

    @app.middleware("http")
    async def privacy(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(RequestValidationError)
    async def malformed(request, exc):
        # Do not echo input, especially a rejected confirmation token.
        return JSONResponse({"error": "请求格式错误，请检查会话编号、消息与操作参数。"}, status_code=422)

    @app.exception_handler(httpx.HTTPError)
    async def unavailable(request, exc):
        return JSONResponse({"error": "商城工具暂时不可用，请稍后核对状态。"}, status_code=503)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(BASE / "index.html")

    @app.get("/app.js", include_in_schema=False)
    def javascript():
        return FileResponse(BASE / "app.js", media_type="text/javascript")

    @app.get("/app.css", include_in_schema=False)
    def css():
        return FileResponse(BASE / "app.css", media_type="text/css")

    @app.get("/api/health")
    def health():
        return {"ok": True, "mode": "LangGraph", "transactions": False,
                "planner": workflow.planner.name if workflow.planner else "rules",
                "tools": "HTTP" if remote else "local"}

    @app.get("/api/orders")
    def orders():
        return {"orders": workflow.tools["catalog"].invoke({"sid": "0" * 64})}

    @app.post("/api/chat")
    def chat(data: Request):
        return workflow.chat(data)

    return app
