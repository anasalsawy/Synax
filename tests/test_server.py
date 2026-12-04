"""The box's own server (synax.server / synax.serverless / synax.auth), driven over
HTTP on CPU: the real session, scheduler, lane records and memory store, a tiny
randomly initialised model, and scripted words (so nothing here says anything
about a trained model's behaviour)."""
import asyncio
import json
import re

import httpx
import pytest

from test_cognition import Scripted, assign, build, call, executes, idle, tool

from synax import auth, serverless
from synax.brain.bmind import BMind
from synax.brain.embed import LocalEmbedder
from synax.brain.store import Store
from synax.brains.lane_registry import LaneRegistry
from synax.server import PersonaServer

HOST = {"x-service-secret": "service-key", "x-persona-id": "7"}


@pytest.fixture
def environment(monkeypatch, tmp_path):
    for name, value in {
        "PERSONA_API_KEY": "service-key", "PERSONA_STORE_DIR": str(tmp_path), "PERSONA_HAND_CAP": "14000",
        "PERSONA_PERSONA_COMMON_CAP": "14000", "PERSONA_CTX_CAP": "14000", "PERSONA_MAX_HANDS": "16",
        "PERSONA_N_PERSONAS": "2",
    }.items():
        monkeypatch.setenv(name, value)
    return tmp_path


async def serve(directory, script):
    """The real PersonaServer with the model swapped for the tiny one."""
    throwaway, _ = build()
    hf = throwaway.hf
    await throwaway.shutdown()
    server = PersonaServer()
    server.hf = hf
    server.registry = LaneRegistry(str(directory / "lanes.db"))
    server.mind = BMind(Store(directory), LocalEmbedder(model_name="hash"))
    interface = server.interface()
    await interface._scheduler.stop()
    interface._scheduler = Scripted(interface._session, script)
    interface._scheduler.start()
    app = server.web_app()
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://box", timeout=120)
    return server, interface, http


async def until(check, what):
    for _ in range(1000):
        if check():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(what)


@pytest.mark.asyncio
@pytest.mark.timeout(180)
async def test_only_the_host_or_a_key_the_host_knows_gets_in(environment, monkeypatch):
    server, it, http = await serve(environment, lambda role, context: "ok")
    asked = []

    def host(request):
        asked.append((str(request.url), request.headers.get("x-internal-secret"), json.loads(request.content)))
        known = json.loads(request.content)["persona_key"] == "user-key"
        return httpx.Response(200 if known else 404, json={"persona_id": 7} if known else {})

    real = httpx.AsyncClient
    monkeypatch.setattr(auth.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(host), **kw))
    try:
        async with http:
            assert (await http.get("/health")).json()["ok"] is True
            for headers in ({}, {"x-service-secret": "wrong", "x-persona-id": "7"},
                            {"x-service-secret": "service-key", "x-persona-id": "seven"},
                            {"authorization": "Bearer user-key"}):  # no host configured yet
                assert (await http.get("/list_lanes", headers=headers)).status_code == 401, headers
            assert asked == []
            monkeypatch.setenv("SAWII_RAILWAY_INTERNAL_URL", "http://host.test/")
            monkeypatch.setenv("GATEWAY_INTERNAL_SECRET", "internal")
            assert (await http.get("/list_lanes", headers={"authorization": "Bearer nobody"})).status_code == 401
            ok = await http.get("/list_lanes", headers={"authorization": "Bearer user-key"})
            assert ok.status_code == 200 and ok.json() == {"lanes": []}
            assert asked[-1] == ("http://host.test/internal/resolve_persona", "internal", {"persona_key": "user-key"})
            assert (await http.get("/v1/models", headers=HOST)).json()["data"][0]["id"] == "persona-l"
    finally:
        await it.shutdown()


@pytest.mark.asyncio
@pytest.mark.timeout(180)
async def test_lane_routes_start_collect_pause_resume_stop(environment):
    def script(role, context):
        if executes(role):
            return ("long " * 300) if "slow job" in context else "lane finished <spawn></spawn>"
        return "ok"

    server, it, http = await serve(environment, script)
    try:
        async with http:
            started = await http.post("/start_lane", headers=HOST, json={"conversation": "count the files"})
            assert started.status_code == 200, started.text
            lane = started.json()["lane_id"]
            done = (await http.post("/collect_lane", headers=HOST, json={"lane_id": lane})).json()
            assert done["text"].split() == ["lane", "finished"] * (len(done["text"].split()) // 2) and "lane finished" in done["text"]  # the worker block it wrote stays inside
            await idle(it)
            row = (await http.get("/list_lanes", headers=HOST)).json()["lanes"][0]
            assert (row["lane_key"], row["status"], row["source"], row["persona_id"]) == (lane, "done", "http", 7)
            await until(lambda: any(f"[lane {lane}]" in r["text"] for r in server.mind.store.recent(7, 20)),
                        "the finished lane never reached memory")

            slow = (await http.post("/start_lane", headers=HOST, json={"conversation": "slow job"})).json()["lane_id"]
            await until(lambda: f"7.{slow}.big" in it._scheduler.live, "never ran")
            assert (await http.post("/lane_running", headers=HOST, json={"lane_id": slow})).json()["running"]
            assert slow in (await http.get("/active_lanes", headers=HOST)).json()["active_lanes"]
            paused = await http.post("/pause_lane", headers=HOST, json={"lane_id": slow})
            assert paused.status_code == 200 and paused.json()["state"]["assignments"] == [["slow job", ""]]
            await idle(it)
            assert (await server.registry.get(7, slow))["status"] == "paused"
            assert (await http.post("/resume_lane", headers=HOST, json={"lane_id": slow})).status_code == 200
            await until(lambda: f"7.{slow}.big" in it._scheduler.live, "never resumed")
            assert (await http.post("/stop_lane", headers=HOST, json={"lane_id": slow})).status_code == 200
            await idle(it)
            assert (await server.registry.get(7, slow))["status"] == "stopped"

            for route in ("collect_lane", "pause_lane", "resume_lane"):
                missing = await http.post(f"/{route}", headers=HOST, json={"lane_id": "R999"})
                assert missing.status_code == 404, route
            other = {**HOST, "x-persona-id": "8"}
            assert (await http.get("/list_lanes", headers=other)).json() == {"lanes": []}
            assert (await http.post("/collect_lane", headers=other, json={"lane_id": lane})).status_code == 404
    finally:
        await it.shutdown()


@pytest.mark.asyncio
@pytest.mark.timeout(180)
async def test_a_subagent_request_runs_as_a_lane_and_replies_without_control_blocks(environment):
    def script(role, context):
        return "The answer is 4. <spawn></spawn>" if executes(role) else "ok"

    server, it, http = await serve(environment, script)
    try:
        async with http:
            r = await http.post("/v1/chat/completions", headers={**HOST, "x-sawii-lane": "R"},
                                json={"messages": [{"role": "user", "content": "add two and two"}]})
            body = r.json()
            assert r.status_code == 200 and body["sawii_lane"] == "R1"
            assert body["choices"][0]["message"]["content"].startswith("The answer is 4.")  # the first worker adds its own words to the lane's result
    finally:
        await it.shutdown()


@pytest.mark.asyncio
@pytest.mark.timeout(400)
async def test_a_many_turn_tool_session_over_the_chat_route(environment):
    """Eight turns of one conversation on one box: each asks for a file, a lane
    calls the tool, the host returns the receipt, the next turn goes on."""
    def script(role, context):
        number = str(max((int(n) for n in re.findall(r"open file-(\d+)", context)), default=0))
        if role == "B":
            if "execution side can" in context and f"RECEIPT-{number}" not in context:
                return assign(f"file{number}", f"open file-{number}")
            return "noted"
        if executes(role):
            if f"RECEIPT-{number}" in context:
                return "done"
            return call("read", path=f"file-{number}")
        return f"turn {number}<needs_result/>" if role == "L" else "ok"

    server, it, http = await serve(environment, script)
    messages = []
    try:
        async with http:
            for turn in range(1, 9):
                messages.append({"role": "user", "content": f"please open file-{turn}."})
                body = {"conversation_id": "long", "messages": messages, "tools": [tool("read")]}
                first = (await http.post("/v1/chat/completions", headers=HOST, json=body)).json()
                reply = first["choices"][0]["message"]
                calls = reply.get("tool_calls") or []
                assert [json.loads(c["function"]["arguments"]) for c in calls] == [{"path": f"file-{turn}"}], (turn, first)
                assert reply["content"] == f"turn {turn}"
                messages.append(reply)
                messages.append({"role": "tool", "tool_call_id": calls[0]["id"], "content": f"RECEIPT-{turn}"})
                second = (await http.post("/v1/chat/completions", headers=HOST, json=body)).json()
                final = second["choices"][0]["message"]
                assert "tool_calls" not in final, (turn, second)
                messages.append(final)
                await idle(it)
            st = it._session._st
            assert st._lane_slot == {} and st._persona_slot == {}
            lanes = await server.registry.list_for_persona(7)
            assert [row["status"] for row in lanes] == ["done"] * 8
            kinds = [e["kind"] for e in it.ledger.events(7)]
            assert "failed" not in kinds
    finally:
        await it.shutdown()


@pytest.mark.asyncio
@pytest.mark.timeout(180)
async def test_the_serverless_worker_answers_ping_while_loading_then_serves(environment, monkeypatch):
    for name in serverless.REQUIRED:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="PERSONA_API_KEY"):
        serverless.create_app()
    monkeypatch.setenv("PERSONA_API_KEY", "service-key")
    monkeypatch.setenv("GATEWAY_INTERNAL_SECRET", "internal")
    monkeypatch.setenv("SAWII_RAILWAY_INTERNAL_URL", "http://host.test")
    with pytest.raises(RuntimeError, match="volume"):
        serverless.create_app()
    monkeypatch.setattr(serverless.os.path, "ismount", lambda p: True)
    monkeypatch.setenv("HF_HOME", str(environment / "hf"))
    release = asyncio.Event()
    loop = asyncio.get_running_loop()

    def load(self):
        asyncio.run_coroutine_threadsafe(release.wait(), loop).result(60)
        self.registry = LaneRegistry(str(environment / "lanes.db"))
        self.mind = BMind(Store(environment), LocalEmbedder(model_name="hash"))

    monkeypatch.setattr(PersonaServer, "load", load)
    app = serverless.create_app()
    inbox, outbox = asyncio.Queue(), asyncio.Queue()
    inbox.put_nowait({"type": "lifespan.startup"})
    running = asyncio.create_task(app({"type": "lifespan", "asgi": {"version": "3.0"}, "state": {}},
                                      inbox.get, outbox.put))
    assert (await outbox.get())["type"] == "lifespan.startup.complete"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://box") as http:
        assert (await http.get("/ping")).status_code == 204
        assert (await http.get("/health")).status_code == 503
        release.set()
        for _ in range(500):
            if (await http.get("/ping")).status_code == 200:
                break
            await asyncio.sleep(0.01)
        assert (await http.get("/ping")).status_code == 200
        assert (await http.get("/health")).json()["ok"] is True
        assert (await http.get("/list_lanes")).status_code == 401
    inbox.put_nowait({"type": "lifespan.shutdown"})
    assert (await outbox.get())["type"] == "lifespan.shutdown.complete"
    await running
