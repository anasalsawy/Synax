"""OpenAI-compatible adapter over PersonaInferenceInterface.

Translates Persona's own events (token / tool_call / done) into the
wire format OpenAI-compatible agent frameworks already know how to
speak: POST /v1/chat/completions, with standard non-streaming
chat.completion objects and standard SSE chat.completion.chunk streams
(including delta.tool_calls), ending the stream with "data: [DONE]".

This file does not execute any tool and does not decide anything -- it
only converts shapes. A client's own disconnect is this adapter's only
notion of cancellation: it polls request.is_disconnected() and sets the
inference interface's cancel_event the moment the client goes away, so
GPU time isn't spent decoding for nobody.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


_log = logging.getLogger("synax.openai_adapter")


def _messages_to_conversation(messages: list[dict]) -> str:
    """Flattens OpenAI's messages list into the flat conversation string
    the rest of Persona (role_prompt, BatchedLobeGroup, etc.) already
    expects -- the same shape every other caller in this codebase uses.
    System messages fold into the top as context, not a special lobe
    system prompt (each lobe already has its own fixed system prompt;
    a caller-supplied system message is additional context, not a
    replacement for it).
    """
    lines = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):  # OpenAI's multi-part content blocks
            content = " ".join(
                part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
            )
        label = {"system": "System", "user": "User", "assistant": "Assistant", "tool": "Tool"}.get(role, role.title())
        lines.append(f"{label}: {content}")
        if role == "tool" and m.get("tool_call_id"):
            lines[-1] = f"Tool (result for {m['tool_call_id']}): {content}"
    return "\n".join(lines)


def _openai_tools_to_template_tools(tools: list[dict] | None) -> list[dict] | None:
    """OpenAI's tools shape ({"type":"function","function":{"name",
    "description","parameters"}}) is already what Qwen's chat template
    expects for its own tools= kwarg -- pass through as-is."""
    return tools


def _last_user_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content", "")
            if isinstance(c, list):
                c = " ".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            return str(c)
    return ""


def register_openai_routes(api: FastAPI, get_interface, auth_dep, *, get_mind=None) -> None:
    """``get_interface`` returns this box's PersonaInferenceInterface;
    ``auth_dep`` resolves the caller to a persona dict; ``get_mind`` returns
    the box-native mind (brain.bmind.BMind) or None.

    A turn: the request goes straight into the L/B/C/V group -- L starts at
    once. B's hand carries B's boards (its own prompt) and B's memory search
    runs alongside, writing what it finds into B's own region. Tools the
    caller offers go to execution only: B assigns, R lanes call, and their
    calls come back as ordinary tool_calls. After the reply: both lines are
    stored on this box and B edits its boards. Nothing here runs ahead of L.
    This file translates; it decides nothing.
    """
    from ..brain.bmind import EDIT_TASK
    from ..brains.cognition import SpeechFilter
    from ..brains.conversation_identity import resolve_conversation_key

    async def _run_as_lane(interface, mind, pid, conversation_key, conversation, user_text, *,
                           source, stream, model_name, completion_id, created):
        """This request as an R lane of its own, led by a big R; what the lane
        wrote (control blocks removed) is the reply."""
        lane_id = await interface.start_lane(
            pid, conversation, conversation_key=conversation_key, source=source, hand_budget=600)
        result = await interface.collect_lane(pid, lane_id)
        spoken = SpeechFilter()
        text = (spoken.feed(getattr(result, "text", "") or "") + spoken.flush()).strip()
        if mind is not None:
            mind.after_turn(int(pid), conversation_key, user_text, text)
        if not stream:
            return JSONResponse({
                "id": completion_id, "object": "chat.completion", "created": created, "model": model_name,
                "sawii_lane": lane_id,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text or None},
                             "finish_reason": "stop"}],
            })

        async def sse():
            for delta, fin in (({"role": "assistant"}, None), ({"content": text}, None), ({}, "stop")):
                yield "data: " + json.dumps({
                    "id": completion_id, "object": "chat.completion.chunk", "created": created,
                    "model": model_name, "sawii_lane": lane_id,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(sse(), media_type="text/event-stream")

    @api.post("/v1/chat/completions")
    async def chat_completions(body: dict, request: Request, persona: dict = auth_dep):
        interface = get_interface()
        pid = persona["id"] if isinstance(persona, dict) and "id" in persona else persona
        conversation_key, _is_continuing = resolve_conversation_key(
            explicit_key=body.get("conversation_id") or (body.get("metadata") or {}).get("conversation_id"),
            headers=dict(request.headers),
        )
        messages = body.get("messages", [])
        conversation = _messages_to_conversation(messages)
        tools = _openai_tools_to_template_tools(body.get("tools"))
        stream = bool(body.get("stream", False))
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or 400
        model_name = body.get("model", "persona-l")
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        mind = get_mind() if get_mind is not None else None
        user_text = _last_user_text(messages)
        if mind is not None and not any(m.get("role") == "assistant" for m in messages):
            # The box owns conversation history: a caller that sends only the
            # newest message (a gateway, a phone turn) gets this
            # conversation's recent lines from the box's own log.
            history = mind.history(int(pid), conversation_key)
            if history:
                head = [m for m in messages if m.get("role") == "system"]
                rest = [m for m in messages if m.get("role") != "system"]
                messages = head + history + rest
                conversation = _messages_to_conversation(messages)
        # L is the speaker of every conversation. Only a caller that asks for
        # execution outright (a host's subagent, lane selector "R") gets a
        # lane: what it sent is that lane's assignment.
        lane_sel = (request.headers.get("x-sawii-lane") or str(body.get("sawii_lane") or "")).strip().upper()
        if lane_sel == "R" and not body.get("tools"):
            return await _run_as_lane(interface, mind, pid, conversation_key, conversation, user_text,
                                      source="subagent", stream=stream, model_name=model_name,
                                      completion_id=completion_id, created=created)
        # Tools belong to execution; the interface keeps them from every other lobe.
        turn_options = dict(tools=tools, tool_choice=body.get("tool_choice"), conversation_key=conversation_key)
        # The caller may require the reply to end with a real verification result.
        if body.get("sawii_require_verification") or request.headers.get("x-sawii-require-verification") == "1":
            turn_options["require_verification"] = True

        text_parts: list[str] = []
        b_fact, b_queue, feed_done, time_note = "", None, asyncio.Event(), ""
        if mind is not None:
            b_fact = mind.boards_text(int(pid))          # B's own prompt (local read)
            time_note = mind.time_note(int(pid), tz=request.headers.get("x-sawii-timezone") or body.get("timezone"))
            b_queue = asyncio.Queue()
            recent = "\n".join(str(m.get("content", ""))[:400] for m in messages[-6:-1]
                               if isinstance(m.get("content"), str))
            asyncio.get_running_loop().create_task(mind.feed(
                int(pid), user_text, b_queue, recent_text=recent,
                live_text=lambda: "".join(text_parts), done=feed_done))

        def _after(reply_text: str) -> None:
            feed_done.set()
            if mind is None:
                return
            mind.after_turn(int(pid), conversation_key, user_text, reply_text,
                            edit_boards=lambda prompt: interface.side_generate(int(pid), EDIT_TASK, prompt))

        cancel_event = asyncio.Event()

        async def watch_disconnect():
            # Real cancellation: the moment the client goes away, stop
            # decoding for them instead of burning GPU time on a stream
            # nobody is reading.
            while not cancel_event.is_set():
                if await request.is_disconnected():
                    cancel_event.set()
                    return
                await asyncio.sleep(0.2)

        watcher = asyncio.create_task(watch_disconnect())

        if not stream:
            tool_calls: list[dict] = []
            finish_reason = "stop"
            verification = None
            try:
                async for ev in interface.stream(
                    pid, conversation, b_fact=b_fact, l_budget=max_tokens, cancel_event=cancel_event, b_inject=b_queue, messages=messages, time_note=time_note,
                    **turn_options,
                ):
                    if ev.type == "token":
                        text_parts.append(ev.text)
                    elif ev.type == "tool_call":
                        tool_calls.append({
                            "id": ev.tool_call_id,
                            "type": "function",
                            "function": {
                                "name": ev.tool_name,
                                "arguments": json.dumps(ev.tool_arguments or {}),
                            },
                        })
                    elif ev.type == "done":
                        finish_reason = ev.finish_reason or "stop"
                        verification = getattr(ev, "verification", None)
            finally:
                cancel_event.set()
                watcher.cancel()
            _after("".join(text_parts))

            message: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) or None}
            if tool_calls:
                message["tool_calls"] = tool_calls
            return JSONResponse({
                **({"sawii_verification": verification} if verification else {}),
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }],
            })

        async def sse() -> Any:
            # First chunk carries the role, matching OpenAI's own stream shape.
            first = {
                "id": completion_id, "object": "chat.completion.chunk", "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(first)}\n\n"
            tool_call_index = 0
            try:
                async for ev in interface.stream(
                    pid, conversation, b_fact=b_fact, l_budget=max_tokens, cancel_event=cancel_event, b_inject=b_queue, messages=messages, time_note=time_note,
                    **turn_options,
                ):
                    if ev.type == "token":
                        text_parts.append(ev.text)
                        chunk = {
                            "id": completion_id, "object": "chat.completion.chunk", "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {"content": ev.text}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                    elif ev.type == "tool_call":
                        chunk = {
                            "id": completion_id, "object": "chat.completion.chunk", "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": {"tool_calls": [{
                                    "index": tool_call_index,
                                    "id": ev.tool_call_id,
                                    "type": "function",
                                    "function": {
                                        "name": ev.tool_name,
                                        "arguments": json.dumps(ev.tool_arguments or {}),
                                    },
                                }]},
                                "finish_reason": None,
                            }],
                        }
                        tool_call_index += 1
                        yield f"data: {json.dumps(chunk)}\n\n"
                    elif ev.type == "done":
                        if (ev.finish_reason or "").startswith("error"):
                            # A failed generation used to end as an empty 200
                            # with nothing in the server log.
                            _log.warning("generation failed (prompt_chars=%d): %s",
                                         len(conversation), ev.finish_reason)
                        final = {
                            "id": completion_id, "object": "chat.completion.chunk", "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": ev.finish_reason or "stop"}],
                        }
                        if getattr(ev, "verification", None):
                            final["sawii_verification"] = ev.verification
                        yield f"data: {json.dumps(final)}\n\n"
            finally:
                cancel_event.set()
                watcher.cancel()
            _after("".join(text_parts))
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    @api.get("/v1/models")
    def list_models(_=auth_dep):
        return {
            "object": "list",
            "data": [{"id": "persona-l", "object": "model", "created": int(time.time()), "owned_by": "sawii"}],
        }
