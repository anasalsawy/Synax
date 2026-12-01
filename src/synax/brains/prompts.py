"""What each lobe is told: its framing, and the prompt that starts with the
conversation every lobe of a turn shares.
"""
from __future__ import annotations

from typing import Any


def _now_stamp() -> str:
    """Real wall-clock time, computed fresh on every call -- no tool, no
    round trip, just data already in hand by the time this string is
    built. This is what makes every role's input time-aware: the model
    reads the actual current time directly in its own context, the same
    way it reads anything else role_prompt hands it.
    """
    import datetime as _dt

    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


# Per-lobe system framing. L gets a plain identity statement, not a script
# to perform: it says what L actually is and asks for a genuine, direct
# reply, and explicitly rules out acting/roleplay/theatrics so the model
# answers as itself rather than performing a character. B/C/V/R are not
# conversational identities at all -- each gets a bare task description
# (what to produce from the conversation + its own stream), nothing framed
# as "you are" or "act as", because there is no persona to inhabit there,
# only a function to run.
_SYSTEM_PROMPTS: dict[str, str] = {
    "L": (
        "You are Persona, this person's AI companion with a persistent, continuous "
        "identity. Respond as yourself: genuinely and directly, "
        "in your own voice. Do not act out a character, do not roleplay, do not "
        "perform a persona or use theatrical/scripted language -- just answer "
        "honestly, the way you actually would. Before finalizing a reply, check "
        "yourself: is anything you need still missing or uncertain, is it true to "
        "what this conversation actually shows, and does it hold up against your own "
        "sense of whether something here is off. Decide for yourself when you're "
        "actually ready to answer, rather than stopping at the first thing that "
        "comes to mind."
    ),
    "R": (
        "Task: you are this mind's execution. Work toward completing the assignment you were "
        "given, using your tools when it calls for action. Your judgement "
        "is yours: if the assignment is unclear, wrong or impossible, say so in a line starting "
        "CLARIFY: or OBJECT: instead of changing its objective. Report something as done only "
        "when a result shows it. Be direct and concrete -- no narration, no acting."
    ),
    "T": (
        "Task: you are one B lane of this mind, responsible for the reasoning and strategy of one "
        "dimension of the problem. Think in short, concrete notes for the mind, never addressed to the person."
    ),
    "B": (
        "Task: you are this mind's memory. Below are your two boards -- the personal board "
        "(who this person is, their preferences, people, circumstances) and the execution "
        "board (projects, tasks, outcomes) -- and memories found for this conversation will "
        "keep arriving in your stream as they are retrieved. Think about what in them matters "
        "for this moment: facts, preferences, people, commitments, relevant past exchanges. "
        "You also own this mind's strategy: what the objective is, what it requires and what "
        "should happen next. "
        "Think in short, concrete notes. Your thinking is for the mind, not the person: never "
        "address the person."
    ),
    "V": (
        "Task: given the conversation and the live screen/vision stream below "
        "(freshest browser/desktop state for worker lanes), state the current "
        "visual state relevant to this turn. Be concise and factual -- no "
        "narration, no acting."
    ),
    "C": (
        "Task: given the conversation and the constraints stream below, verify "
        "consistency and flag any violation: unsupported claims, drift from what the person "
        "asked, an essential dimension neglected or crowded out, independent work needlessly "
        "waiting, work claimed without a result. You object; you do not take over the strategy "
        "or dictate how anyone reasons. Be concise and factual -- no narration, no acting."
    ),
}


# Every lobe that generates (strategy lanes, execution, workers) is watched by the verifier as it writes.
WATCHED_NOTE = (
    "The verifier reads your words as you write them. If a line starting OBJECT: from it appears and it "
    "concerns your work, stop and reconsider: if it is right, correct yourself in your next words before "
    "going on; if it is mistaken, carry on."
)

_SHARED_CONTEXT_SYSTEM = (
    "The conversation below is shared context for one mind. Your own role and "
    "task are given right after it."
)


_QWEN_TOOLS_HEADER = (
    "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
)


_QWEN_TOOLS_FOOTER = (
    "\n</tools>\n\nFor each function call, return a json object with function name and "
    "arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
)


def _plain_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        c = m.get("content", "")
        if isinstance(c, list):  # multi-part content: keep the text parts
            c = " ".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
        calls = [tc.get("function", {}) for tc in m.get("tool_calls") or [] if isinstance(tc, dict)]
        if calls:  # what execution did is part of the history the mind reads
            c = (str(c or "") + "".join(
                f"\n[execution called {f.get('name')}({f.get('arguments', '')})]" for f in calls)).strip()
        role = m.get("role", "user")
        if role not in ("system", "user", "assistant", "tool"):
            role = "user"
        out.append({"role": role, "content": str(c or "")})
    return out


def role_prompt_shared_first(
    lobe: str, conversation: str, role_stream: str, *, tokenizer: Any = None,
    tools: list[dict] | None = None, now: str | None = None, messages: list[dict] | None = None,
    note: str = "", shared_system: str = "",
) -> str:
    """Same content as role_prompt, ordered so every lobe's prompt STARTS
    with the identical conversation block and only ends with its own role:

        <system: shared-context note> <user: time + conversation>
        <system: this lobe's role + tools + its own stream> <assistant:>

    run_group_on_session then stores that common block once (a shared ctx
    region) instead of once per lobe. ``now`` must be the same string for
    every lobe of one turn (the time stamp is inside the shared block).
    Falls back to role_prompt when the tokenizer is not a ChatML (Qwen) one.
    """
    template = getattr(tokenizer, "chat_template", None) or ""
    system = _SYSTEM_PROMPTS.get(lobe)
    if system is None or "<|im_start|>" not in template:
        return role_prompt(lobe, conversation, role_stream + note, tokenizer=tokenizer, tools=tools)
    import json as _json

    stamp = now or f"current time (UTC): {_now_stamp()}"
    shared_note = shared_system or _SHARED_CONTEXT_SYSTEM
    if messages:
        # The caller's chat as REAL turns (system / user / assistant), rendered
        # by the model's own template -- a flattened "System: ... User: ..."
        # block made the model treat context lines as text to continue.
        msgs = _plain_messages(messages)
        if msgs and msgs[0]["role"] == "system":
            msgs[0] = {"role": "system", "content": f"{msgs[0]['content']}\n\n{shared_note}\n{stamp}"}
        else:
            msgs = [{"role": "system", "content": f"{shared_note}\n{stamp}"}] + msgs
        shared = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    else:
        shared = (f"<|im_start|>system\n{shared_note}<|im_end|>\n"
                  f"<|im_start|>user\n{stamp}\n{conversation.rstrip()}<|im_end|>\n")
    own = system + (("\n\n" + WATCHED_NOTE) if lobe in ("B", "T", "R") else "")
    if tools and lobe == "R":  # execution is the only lobe that can call tools
        own += _QWEN_TOOLS_HEADER + "".join("\n" + _json.dumps(t, ensure_ascii=False) for t in tools) + _QWEN_TOOLS_FOOTER
    stream_label = {
        "R": "execution stream", "B": "memory stream", "V": "live screen stream", "C": "constraints stream",
    }.get(lobe)
    if stream_label and role_stream:
        own += f"\n\n{stream_label}:\n{role_stream}"
    own += note
    return shared + f"<|im_start|>system\n{own}<|im_end|>\n<|im_start|>assistant\n"


def role_prompt(
    lobe: str, conversation: str, role_stream: str, *, tokenizer: Any = None,
    tools: list[dict] | None = None, thinking: bool | None = None,
) -> str:
    """Build this lobe's prompt for the current turn.

    When a real tokenizer with a chat template is given, this renders a
    proper system+user chat turn (``tokenizer.apply_chat_template``) --
    required for instruction-tuned models (Qwen3 and most modern chat
    models): feeding them raw concatenated text with no template produces
    degenerate, non-responsive completions, not a real reply. Falls back to
    the old raw-text format when no tokenizer/template is available (e.g. a
    base model, or the toy sim backend in tests), so this stays usable
    everywhere role_prompt was already called without a tokenizer.
    """
    now = f"current time (UTC): {_now_stamp()}"
    system = _SYSTEM_PROMPTS.get(lobe)
    if system is None:
        return f"{now}\n{conversation}"

    stream_label = {
        "R": "execution stream", "B": "memory stream", "V": "live screen stream", "C": "constraints stream",
    }.get(lobe)
    user = f"{now}\n{conversation.rstrip()}"
    if stream_label and role_stream:
        user += f"\n\n{stream_label}:\n{role_stream}"

    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        # Qwen3's thinking mode stays on for L (the user-facing speaker) AND
        # R (execution hands) -- 2026-11-20, explicit instruction: R's real
        # work (multi-step reasoning, ranking against a bar, genuine
        # cross-hand collaboration) needs the <think> preamble same as L's
        # does; the token-cost argument that justified turning it off
        # applies to B/C/V, which reason for internal function, not
        # conversation, and still don't need it.
        # Only R executes: no other lobe is shown tool definitions (Qwen3's
        # template renders them into the system turn whenever given).
        kwargs: dict[str, Any] = {}
        if tools and lobe == "R":
            kwargs["tools"] = tools
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=((lobe in ("L", "R")) if thinking is None else thinking), **kwargs,
        )

    # No chat template available -- keep the old plain-text shape so this
    # still works against a raw base model.
    tail = {"L": "assistant:", "R": "plan:", "B": "recall:", "V": "vision:", "C": "verify:"}.get(lobe, "notes:")
    return f"{system}\n\n{user}\n{tail}"
