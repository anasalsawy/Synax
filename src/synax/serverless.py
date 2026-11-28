"""RunPod load-balancer worker around server.PersonaServer.

/ping answers 204 while the model loads and 200 once the API is ready. The
platform does not route lifespan events to the inner app, so its shutdown runs
from here.
"""
from __future__ import annotations

import asyncio
import os
import pathlib
import sys
import traceback
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Response

from .server import PersonaServer

VOLUME = pathlib.Path("/runpod-volume")
REQUIRED = ("PERSONA_API_KEY", "GATEWAY_INTERNAL_SECRET", "SAWII_RAILWAY_INTERNAL_URL")


def create_app():
    for key in REQUIRED:
        if not os.environ.get(key, "").strip():
            raise RuntimeError(f"{key} must be configured")
    if not os.path.ismount(VOLUME):
        raise RuntimeError("Persistent Runpod volume required for lane state and model cache")
    os.environ.setdefault("HF_HOME", str(VOLUME / "hf-cache"))
    os.environ.setdefault("PERSONA_STORE_DIR", str(VOLUME / "persona-store"))
    state: dict = {"app": None, "server": None}

    @asynccontextmanager
    async def lifespan(app):
        server = state["server"] = PersonaServer()

        async def initialize():
            try:
                await asyncio.to_thread(server.load)
                state["app"] = server.web_app()
            except Exception:
                # A failed load must kill the worker: otherwise /ping answers
                # 204 ("initializing") forever, with no error, on a billed GPU.
                traceback.print_exc()
                sys.stderr.flush()
                os._exit(1)

        task = asyncio.create_task(initialize())
        try:
            yield
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            if server._interface is not None:
                await server._interface.shutdown()

    app = FastAPI(lifespan=lifespan)

    @app.get("/ping")
    async def ping():
        return Response(status_code=200 if state["app"] is not None else 204)

    class Router:
        async def __call__(self, scope, receive, send):
            if scope["type"] != "http" or scope.get("path") == "/ping":
                return await app(scope, receive, send)
            if state["app"] is None:
                return await Response(status_code=503)(scope, receive, send)
            return await state["app"](scope, receive, send)

    return Router()


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    if int(os.environ.get("PORT_HEALTH", str(port))) != port:
        raise RuntimeError("PORT and PORT_HEALTH must match")
    uvicorn.run(create_app(), host="0.0.0.0", port=port, lifespan="on")


if __name__ == "__main__":
    main()
