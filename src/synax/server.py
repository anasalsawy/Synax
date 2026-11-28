"""The box's HTTP API: the OpenAI-compatible chat routes and R lane control
over one model, one shared session, the mind's memory and the lane records.

Heavy imports happen inside the methods, so a caller can set the model cache and
storage environment first (serverless.py does).
"""
from __future__ import annotations

import asyncio
import copy
import os
import pathlib
from contextlib import asynccontextmanager
from typing import Any

# Request must be a module-level name: with postponed annotations FastAPI
# resolves it from here, and otherwise treats it as a query parameter.
from fastapi import Depends, FastAPI, Header, HTTPException, Request

MODEL_DEFAULT = "Qwen/Qwen3-VL-32B-Instruct-FP8"


def store_dir() -> str:
    return os.environ.get("PERSONA_STORE_DIR") or str(pathlib.Path.home() / "persona_store")


def _jsonable(v: Any) -> Any:
    if hasattr(v, "__dict__"):
        return {k: _jsonable(x) for k, x in vars(v).items() if not k.startswith("_")}
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


class PersonaServer:
    def __init__(self) -> None:
        self.model_name = os.environ.get("PERSONA_UNIFIED_MODEL", MODEL_DEFAULT)
        self.hf: Any = None
        self.mind: Any = None
        self.registry: Any = None
        self._interface: Any = None

    def load(self) -> None:
        """Weights, the mind's memory (conversation log, embeddings and B's two
        boards) and the durable lane records, all on this box."""
        if not os.environ.get("HF_TOKEN") and os.environ.get("HUGGING_FACE_HUB_TOKEN"):
            os.environ["HF_TOKEN"] = os.environ["HUGGING_FACE_HUB_TOKEN"]
        from .brain.bmind import BMind
        from .brain.embed import LocalEmbedder
        from .brain.store import Store
        from .brains.lane_registry import LaneRegistry
        from .brains.model import HFBundle

        self.hf = HFBundle(self.model_name)
        directory = store_dir()
        os.makedirs(directory, exist_ok=True)
        self.registry = LaneRegistry(os.path.join(directory, "lanes.db"))
        self.mind = BMind(Store(directory), LocalEmbedder())
        print(f"loaded {self.model_name} on {self.hf.device}")

    def interface(self) -> Any:
        """The one inference interface of this process, built on first use from
        inside the running event loop (its scheduler needs one)."""
        if self._interface is None:
            from .brains.inference_interface import PersonaInferenceInterface
            from .brains.scoring import ScoreLog

            # C's scores are kept beside the mind's own data: they are the
            # record any later learning would be built from.
            scores = os.environ.get("PERSONA_SCORE_LOG") or os.path.join(store_dir(), "c_scores.jsonl")
            interface = PersonaInferenceInterface(self.hf, registry=self.registry, score_log=ScoreLog(scores))
            mind = self.mind

            def lane_finished(persona_id: Any, lane_key: str, state: dict) -> None:
                """A finished lane becomes something the mind can recall."""
                words = "\n\n".join(t for t in (state.get("pieces") or {}).values() if t)
                if not words:
                    return
                text = f"[lane {lane_key}] goal: {state.get('goal', '')}\n{words}"
                verdict = ((state.get("verifier") or {}).get("text") or "").strip()
                if verdict:
                    text += f"\n[C verdict] {verdict[:600]}"
                mind.after_turn(int(persona_id), f"lane:{lane_key}", "", text)

            interface.on_lane_finished = lane_finished
            self._interface = interface
        return self._interface

    def web_app(self) -> FastAPI:
        from .adapters.openai_adapter import register_openai_routes
        from .auth import resolve_persona
        from .brains.cognition import SpeechFilter
        from .brains.conversation_identity import resolve_conversation_key

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            yield
            if self._interface is not None:
                await self._interface.shutdown()

        api = FastAPI(lifespan=lifespan)

        async def auth(
            authorization: str | None = Header(default=None),
            x_service_secret: str | None = Header(default=None),
            x_persona_id: str | None = Header(default=None),
        ) -> dict:
            return await resolve_persona(
                authorization, service_secret=x_service_secret, service_persona_id=x_persona_id)

        # Every lane route is async: building the interface needs the event loop.
        @api.post("/start_lane")
        async def start_lane(body: dict, request: Request, persona: dict = Depends(auth)):
            explicit = body.get("conversation_id") or (body.get("metadata") or {}).get("conversation_id")
            key, _ = resolve_conversation_key(explicit_key=explicit, headers=dict(request.headers))
            lane_id = await self.interface().start_lane(
                persona["id"], body["conversation"], conversation_key=key, source="http",
                hand_budget=body.get("hand_budget", 600))
            return {"lane_id": lane_id, "conversation_key": key}

        @api.post("/collect_lane")
        async def collect_lane(body: dict, persona: dict = Depends(auth)):
            try:
                result = copy.copy(await self.interface().collect_lane(
                    persona["id"], body["lane_id"], timeout_s=body.get("timeout_s")))
            except KeyError:
                raise HTTPException(status_code=404, detail=f"unknown lane_id {body['lane_id']!r}")
            except asyncio.TimeoutError:  # still running: poll again
                return {"status": "still_running", "lane_id": body["lane_id"]}
            spoken = SpeechFilter()  # control blocks stay inside the box
            result.text = (spoken.feed(result.text) + spoken.flush()).strip()
            return _jsonable(result)

        @api.get("/active_lanes")
        async def active_lanes(persona: dict = Depends(auth)):
            return {"active_lanes": list(self.interface().active_lanes(persona["id"]))}

        @api.post("/lane_running")
        async def lane_running(body: dict, persona: dict = Depends(auth)):
            return {"running": self.interface().lane_running(persona["id"], body["lane_id"])}

        @api.post("/pause_lane")
        async def pause_lane(body: dict, persona: dict = Depends(auth)):
            try:
                state = await self.interface().pause_lane(persona["id"], body["lane_id"])
            except KeyError:
                raise HTTPException(status_code=404, detail=f"unknown or not-running lane_id {body['lane_id']!r}")
            return {"paused": body["lane_id"], "state": _jsonable(state)}

        @api.post("/resume_lane")
        async def resume_lane(body: dict, persona: dict = Depends(auth)):
            try:
                await self.interface().resume_lane(
                    persona["id"], body["lane_id"], hand_budget=body.get("hand_budget", 300))
            except KeyError:
                raise HTTPException(status_code=404, detail=f"unknown lane_id {body['lane_id']!r}")
            return {"resumed": body["lane_id"]}

        @api.post("/stop_lane")
        async def stop_lane(body: dict, persona: dict = Depends(auth)):
            await self.interface().stop_lane(persona["id"], body["lane_id"])
            return {"stopped": body["lane_id"]}

        @api.get("/list_lanes")
        async def list_lanes(status: str | None = None, persona: dict = Depends(auth)):
            """Every lane of the caller's persona, from any conversation."""
            lanes = await self.interface().list_persona_lanes(persona["id"], status=status)
            return {"lanes": _jsonable(lanes)}

        @api.get("/health")
        def health():
            commit = pathlib.Path(__file__).resolve().parents[2] / "DEPLOYED_COMMIT"
            return {"ok": True, "model": self.model_name,
                    "commit": commit.read_text().strip() if commit.exists() else "unknown"}

        register_openai_routes(api, self.interface, Depends(auth), get_mind=lambda: self.mind)
        return api


def main() -> None:
    """A local run: load, then serve on PERSONA_HOST:PERSONA_PORT."""
    import uvicorn

    server = PersonaServer()
    server.load()
    uvicorn.run(server.web_app(), host=os.environ.get("PERSONA_HOST", "127.0.0.1"),
                port=int(os.environ.get("PERSONA_PORT", "8000")))


if __name__ == "__main__":
    main()
