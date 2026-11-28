"""Run a group of hands on the persistent shared-attention session.

Sharing is real attention, not injection: a hand's query attends over the live
key/value cache of every hand it is allowed to read
(shared_mind/sharing_policy.py), with the model's own trained mechanism. Each
hand runs its own loop through the scheduler, which batches whatever steps are
pending, and its finished words move into the history its readers can see.
"""
from __future__ import annotations

import asyncio
import contextlib
import time
from typing import Any, Callable

import torch

from .results import WorkerResult, WorkerTiming
from .hogwild_session import HogwildSession


async def run_group_on_session(
    session: HogwildSession,
    roles: tuple[str, ...],
    prompts: dict[str, str],
    max_new_tokens: dict[str, int],
    tok: Any,
    *,
    scheduler: Any,
    on_token: Callable[[str, str, int], None] | None = None,
    on_role_finished: Callable[[str, "WorkerResult"], None] | None = None,
    name_prefix: str = "",
    task: int | str = "*",
    unseen: bool = False,
    share_prefix: bool = True,
    min_shared_prefix: int = 32,
    inject: "dict[str, asyncio.Queue] | None" = None,
    fatal_roles: "frozenset[str] | None" = None,
) -> dict[str, WorkerResult]:
    """Run a group of hands to completion against the one persistent session,
    shared with whatever else is live (another turn, other lanes' hands).

    ``scheduler`` coalesces every pending step of every live group into one
    batched forward per tick. ``name_prefix`` keeps two groups' equal role
    names apart in the session's hand registry (the physical hand name is
    ``f"{name_prefix}{role}"``). ``task`` is who this group belongs to --
    (persona_id, "*") for the mind, (persona_id, lane_key) for an R lane --
    and decides what it may attend to (shared_mind/sharing_policy.py).

    ``unseen``: the hands read their peers, no peer attends to them, and their
    words are dropped when they finish (HogwildSession.set_unseen).
    ``inject`` and ``fatal_roles``: see _run_roles_independently.
    """
    device = session.hf.device
    hand_name = {r: f"{name_prefix}{r}" for r in roles}
    # Claim every role's hand as one atomic group, so a group either gets all
    # its slots or raises with nothing claimed.
    claim = asyncio.ensure_future(
        asyncio.to_thread(session.claim_hands, [hand_name[r] for r in roles], task))
    try:
        await asyncio.shield(claim)
    except asyncio.CancelledError:
        # the claim thread still completes: hand the slots back
        with contextlib.suppress(Exception):
            await claim
        if claim.done() and claim.exception() is None:
            for r in roles:
                session.remove_hand(hand_name[r])
        raise
    if unseen:
        # Observer group: reads every peer it may see, but no peer attends to
        # it and its content is dropped (not promoted to shared history) when
        # it finishes -- HogwildSession.set_unseen.
        for r in roles:
            session.set_unseen(hand_name[r])

    timing_start = time.perf_counter()
    wall_anchor, perf_anchor = time.time(), timing_start
    pieces: dict[str, list[str]] = {r: [] for r in roles}
    token_ids_out: dict[str, list[int]] = {r: [] for r in roles}
    first_token_at: dict[str, float | None] = {r: None for r in roles}
    role_finished_at: dict[str, float | None] = {r: None for r in roles}

    def build_result(role: str) -> WorkerResult:
        wt = WorkerTiming(lobe=role)
        wt.compute_started_at = timing_start
        wt.first_token_at = first_token_at[role]
        wt.finished_at = role_finished_at[role] if role_finished_at[role] is not None else time.perf_counter()
        wt.decode_steps = len(token_ids_out[role])
        wt.wall_anchor = wall_anchor
        wt.perf_anchor = perf_anchor
        return WorkerResult(lobe=role, text="".join(pieces[role]).strip(), token_ids=list(token_ids_out[role]), timing=wt)

    try:
        cpu_ids = {r: list(tok(prompts[r])["input_ids"]) for r in roles}
        full_ids = {r: torch.tensor([cpu_ids[r]], device=device) for r in roles}
        own_ids = dict(full_ids)
        # One copy of what the group's prompts have in common (the turn's
        # conversation, the lane's goal) instead of one per hand: written once
        # into a shared ctx region every hand of this group attends to, then
        # each hand prefills only its own remainder. Token-for-token the same
        # sequence each hand saw before. Falls back to full prompts when the
        # session has no free ctx region.
        share = getattr(session, "share_prefix", None)
        if share_prefix and share is not None and len(roles) >= 2:
            def _lcp(a, b):
                n = min(len(a), len(b))
                i = 0
                while i < n and a[i] == b[i]:
                    i += 1
                return i
            # The largest set of hands that genuinely share a prefix (a lane's
            # r1/r2/r3 share their goal; its verifier, a C prompt, does not).
            best: list[str] = []
            for ref in roles:
                grp = [r for r in roles if r == ref or _lcp(cpu_ids[ref], cpu_ids[r]) >= min_shared_prefix]
                if len(grp) > len(best):
                    best = grp
            if len(best) >= 2:
                seqs = [cpu_ids[r] for r in best]
                p = min(len(s) for s in seqs) - 1  # every hand keeps >= 1 token of its own
                for s in seqs[1:]:
                    p = min(p, _lcp(seqs[0], s))
                if p >= min_shared_prefix:
                    ctx = await asyncio.to_thread(share, [hand_name[r] for r in best], full_ids[best[0]][:, :p])
                    if ctx is not None:
                        for r in best:
                            own_ids[r] = full_ids[r][:, p:]
        # Each hand's own prompt part (its role instructions -- or its whole
        # prompt when nothing is shared) is private to it: peers see every
        # token it generates, not the instructions it was given.
        set_plen = getattr(session, "set_prompt_len", None)
        if set_plen is not None:
            for r in roles:
                set_plen(hand_name[r], own_ids[r].shape[-1])
        return await _run_roles_independently(
            session, scheduler, roles, own_ids, max_new_tokens, tok, device, hand_name,
            pieces, token_ids_out, first_token_at, role_finished_at, build_result,
            on_token=on_token, on_role_finished=on_role_finished, inject=inject,
            fatal_roles=fatal_roles,
        )
    except (Exception, asyncio.CancelledError):
        # CancelledError is a BaseException (not Exception) since Python
        # 3.8 specifically so a bare `except Exception` does NOT catch
        # it -- which meant a cancelled turn (the Persona inference
        # interface's real cancellation path) never freed its hands,
        # permanently leaking occupied slots out of max_hands until the
        # session got exhausted. Clean up for both, then re-raise either
        # one unchanged -- this is cleanup, not recovery.
        for r in roles:
            if hand_name[r] in session.live_hands():
                await asyncio.to_thread(session.remove_hand, hand_name[r])
        raise


async def _run_roles_independently(
    session, scheduler, roles, own_ids, max_new_tokens, tok, device, hand_name,
    pieces, token_ids_out, first_token_at, role_finished_at, build_result, *,
    on_token=None, on_role_finished=None, inject=None, fatal_roles=None,
) -> dict:
    """Every role runs its OWN loop (prefill, then one step at a time) through
    the scheduler, which coalesces whatever steps are pending into one batched
    forward. Nothing waits for the slowest prompt: L (scheduler priority) is
    prefilled first and speaks its first token the moment its prompt is in,
    while B/C/V are still loading theirs and join the shared steps as they
    finish. Peers see each other's tokens exactly as in lockstep -- through the
    shared regions, as soon as they are written.

    ``inject``: role -> asyncio.Queue of text. Whatever arrives (B's memory
    search results) is written into THAT role's own region mid-turn and the
    role continues from it; it never touches another role's prompt. Injected
    tokens count toward the hand's space, not its generation budget.

    ``fatal_roles``: roles whose failure fails the group (default: all). For a
    turn this is {"L"} -- a failing B/C/V ends only itself.
    """
    eos_id = tok.eos_token_id
    fatal = frozenset(roles) if fatal_roles is None else frozenset(fatal_roles)
    gen = {r: 0 for r in roles}
    room = getattr(session, "hand_room", None)

    def emit(r, tid, step):
        piece = tok.decode([tid], skip_special_tokens=True)
        pieces[r].append(piece)
        token_ids_out[r].append(tid)
        gen[r] += 1
        if first_token_at[r] is None:
            first_token_at[r] = time.perf_counter()
        if on_token is not None:
            on_token(r, piece, step)

    async def finish(r):
        if role_finished_at[r] is None:
            role_finished_at[r] = time.perf_counter()
            await asyncio.to_thread(session.remove_hand, hand_name[r])
            if on_role_finished is not None:
                on_role_finished(r, build_result(r))

    def done(r, tid):
        return tid == eos_id or gen[r] >= max_new_tokens[r]

    async def force(r, ids, step):
        if room is not None:  # keep space for the rest of this role's generation
            free = room(hand_name[r]) - (max_new_tokens[r] - gen[r]) - 8
            if free <= 0:
                return None
            ids = ids[:, :free]
        tid = await scheduler.request_prefill(hand_name[r], ids)
        text = tok.decode(ids[0].tolist(), skip_special_tokens=True)
        pieces[r].append(text)
        token_ids_out[r].extend(ids[0].tolist())
        if on_token is not None:
            on_token(r, text, step)
        emit(r, tid, step)
        return tid

    async def role_loop(r):
        try:
            tid = await scheduler.request_prefill(hand_name[r], own_ids[r])
            emit(r, tid, -1)
            step = 0
            while not done(r, tid):
                q = inject.get(r) if inject else None
                forced = None
                if q is not None and not q.empty():
                    text = q.get_nowait()
                    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                    forced = await force(r, ids, step)
                if forced is not None:
                    tid = forced
                else:
                    tid = await scheduler.request_step(hand_name[r], torch.tensor([[tid]], device=device))
                    emit(r, tid, step)
                step += 1
            await finish(r)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            await finish(r)
            if r in fatal:
                raise
            import logging
            logging.getLogger(__name__).warning("role %s ended early: %r", r, exc)

    tasks = [asyncio.create_task(role_loop(r)) for r in roles]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    return {r: build_result(r) for r in roles}
