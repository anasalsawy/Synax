"""Conversation/runner identification -- deliberately isolated from the
R-lane registry and the inference architecture (lane_registry.py,
inference_interface.py) so this ONE piece can be upgraded later (a real
``x-cursor-conversation-id`` header if Cursor ever ships one, a local
proxy that injects one, an explicit field some other compatible host
sends) without touching the registry, HogwildSession, or SharedAttention
at all. Nothing downstream of resolve_conversation_key() knows or cares
how the key was produced.

Current mechanism, and why it is this narrow:

Investigated directly (Nov 2026): Cursor's own forum has Cursor staff
confirming that Cursor's "Override OpenAI Base URL" (BYOK) path sends NO
conversation or agent identity header or field at all -- every request
looks identical at the HTTP layer, whether it's turn 5 of conversation 1
or turn 1 of a brand-new subagent run. A proposed fix
(x-cursor-conversation-id / x-cursor-agent-id / x-cursor-parent-agent-id)
exists only as an open feature request, not shipped.

A content-hash heuristic (fingerprinting the first message in the
resent-each-turn ``messages`` array) was considered and explicitly
rejected: Cursor is known to run context-compaction on long
conversations, which can drop the very message being hashed -- silently
merging two unrelated conversations' execution state under one lane the
moment that happens. That is exactly the failure requirement #6 forbids,
so this module never does it.

So: until a host gives us something real, resolve_conversation_key()
returns a FRESH, never-reused key every time it's asked with nothing to
go on. This is safe (it can only ever create one lane too many, never
merge two conversations into one) but not continuous -- a host that
sends no identifier gets a new lane every request, not just every "new
conversation". That is the honest cost of having no reliable anchor yet;
it is reported here, not hidden behind a guess.

A host that DOES provide a real identifier -- an explicit field in its
request body, a recognized header, or a caller-supplied id from a wrapper
Persona controls itself (a companion host, a CLI, a test harness) -- should
pass it as ``explicit_key``, or it's picked up automatically from one of
the header names below. That path is trusted verbatim and is_continuing
is True, telling the registry to look for an EXISTING lane under that key
rather than always opening a new one.
"""
from __future__ import annotations

import uuid

# Names to check, in order, should a host ever send one. None of these are
# populated by Cursor's BYOK path today (confirmed above) -- kept here so
# the day Cursor (or another host) ships x-cursor-conversation-id, or a
# locally-run proxy injects x-session-id, picking it up needs no change
# anywhere else in the inference stack, only this list.
_HEADER_NAMES = (
    "x-cursor-conversation-id",
    "x-cursor-agent-id",
    "x-conversation-id",
    "x-session-id",
    "x-runner-id",
)


def resolve_conversation_key(
    *, explicit_key: str | None = None, headers: dict | None = None,
) -> tuple[str, bool]:
    """Returns (conversation_key, is_continuing).

    is_continuing is True only when a real identifier was actually
    supplied (explicit_key, or one of _HEADER_NAMES present in headers) --
    the caller uses this to decide whether to look up an EXISTING lane for
    this key or always create a new one. Never derived from message
    content; see module docstring for why.
    """
    if explicit_key:
        return str(explicit_key), True
    headers = headers or {}
    lower = {k.lower(): v for k, v in headers.items()}
    for name in _HEADER_NAMES:
        val = lower.get(name)
        if val:
            return str(val), True
    return f"anon-{uuid.uuid4().hex}", False
