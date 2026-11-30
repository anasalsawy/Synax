"""Persona wiring check: for each feature, is it WIRED from a live entry point,
or is it CODE BUT NOT WIRED, or MISSING?

    python tools/persona_check.py            # wiring report (reads code only)
    python tools/persona_check.py --json f   # + machine-readable

Each feature is defined by (a) where its code lives and (b) the chain of
links that connect it to a live entry point -- each link is "this function
contains a call matching that". Links are found in the parsed code (AST),
so comments and docstrings never count. A feature is:

  WIRED              its code exists and every link in the chain is present
                     (every link printed with file:line)
  CODE BUT NOT WIRED its code exists but at least one link is missing (named)
  MISSING            its code does not exist

Nothing is executed. Exit code 1 if anything is not WIRED.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = "src/synax/"
_cache: dict[str, tuple[str, ast.AST]] = {}


def _tree(rel: str):
    if rel not in _cache:
        p = ROOT / rel
        if not p.exists():
            return None, None
        src = p.read_text(encoding="utf-8")
        _cache[rel] = (src, ast.parse(src))
    return _cache[rel]


def _func(rel: str, path: str):
    """Find a function by dotted path inside a file: 'Class.method' or
    'outer.inner' (nested route handlers)."""
    src, tree = _tree(rel)
    if tree is None:
        return None, None
    node = tree
    for part in path.split("."):
        found = None
        for n in ast.walk(node) if node is tree else ast.iter_child_nodes(node):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == part:
                found = n
                break
        if found is None:  # nested defs may sit deeper (inside if/try blocks)
            for n in ast.walk(node):
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == part:
                    found = n
                    break
        if found is None:
            return src, None
        node = found
    return src, node


def exists(rel: str, path: str) -> str | None:
    src, node = _func(rel, path)
    return f"{rel}:{node.lineno}" if node is not None else None


def calls(rel: str, path: str, pattern: str) -> str | None:
    """file:line of the first call inside that function (its own body and
    any nested function) whose source matches `pattern`, else None."""
    src, node = _func(rel, path)
    if node is None:
        return None
    rx = re.compile(pattern, re.S)
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            seg = ast.get_source_segment(src, n) or ""
            if rx.search(seg):
                return f"{rel}:{n.lineno}"
    return None


# --------------------------------------------------------------------- features
# code: (file, function) that IS the feature.  links: (description, file, function, call-regex)
ADP, II = SRC + "adapters/openai_adapter.py", SRC + "brains/inference_interface.py"
HG, HS, ATT = SRC + "brains/hogwild_group.py", SRC + "brains/hogwild_session.py", SRC + "shared_mind/attention.py"
BM, SRV = SRC + "brain/bmind.py", SRC + "server.py"
FUS, BIGR = SRC + "shared_mind/fusion.py", SRC + "brains/big_r.py"
# Parts of the earlier application that are not in this repository yet (docs/MISSING.md).
HOST, VOICE, LIFE = SRC + "host/mind.py", SRC + "voice/calls.py", SRC + "life/initiative.py"

FEATURES = [
    ("Box chat runs the L/B/C/V group in Hogwild shared attention", (ATT, "SharedAttention.layout"), [
        ("box chat route streams the group", ADP, "register_openai_routes.chat_completions", r"interface\.stream\("),
        ("stream runs the group", II, "PersonaInferenceInterface.stream", r"run_group_on_session\("),
        ("group runs per-role loops through the scheduler", HG, "run_group_on_session", r"_run_roles_independently\("),
        ("session patches the model with shared attention", HS, "HogwildSession._ensure_started", r"SharedAttention\("),
        ("the server serves those routes", SRV, "PersonaServer.web_app", r"register_openai_routes\("),
    ]),
    ("Activations shared through the layers: every attention layer reads the other lobes' live keys/values",
     (ATT, "_shared_forward"), [
        ("session patches every attention layer's forward with the shared one", ATT, "SharedAttention.__init__", r"types\.MethodType\(_shared_forward"),
        ("each layer reads the regions of every peer the hand can see", ATT, "_shared_forward", r"st\.decode_plan\(|_static_attend\("),
        ("live session builds that shared attention", HS, "HogwildSession._ensure_started", r"SharedAttention\("),
    ]),
    ("In-batch layer fusion: hidden states of all rows in a step fused at every layer", (FUS, "_cross_mix"), [
        ("live session builds the layer fusion", HS, "HogwildSession._ensure_started", r"LiveFusion\("),
        ("fusion hooks every layer of the model", FUS, "LiveFusion.__init__", r"register_forward_hook\("),
        ("each hooked layer fuses the step's rows", FUS, "LiveFusion._make_hook", r"_cross_mix\("),
        ("every decode step prepares the fusion inputs", HS, "HogwildSession.step", r"_fusion\.prepare\("),
    ]),
    ("Crossing (secondary): activation signals published/consumed across groups",
     (SRC + "brains/crossing.py", "Crossing.publish"), [
        ("live fusion owns a Crossing instance", FUS, "LiveFusion.__init__", r"Crossing\("),
        ("each step reads outside hands' Crossing signals", FUS, "LiveFusion.prepare", r"crossing\.latest_ready\("),
        ("each step publishes its rows to Crossing", FUS, "LiveFusion.publish", r"crossing\.publish\("),
        ("the session step publishes after every forward", HS, "HogwildSession.step", r"_fusion\.publish\("),
    ]),
    ("Sharing permissions: attention persona-wide; activation only along listed routes", (SRC + "shared_mind/sharing_policy.py", "can_inject"), [
        ("attention layout asks which peers it may read", ATT, "SharedAttention.layout", r"peers_of\("),
        ("the peer list asks the attention policy", ATT, "SharedAttention.peers_of", r"can_attend\("),
        ("a peer reader reads only that same list", ATT, "SharedAttention._peer_plan", r"peers_of\("),
        ("directed attention asks the direction policy", SRC + "shared_mind/signals.py", "Signals.direct", r"can_direct\("),
        ("steering requests ask the activation policy", SRC + "shared_mind/steering.py", "Steering.request", r"can_inject\("),
        ("layer fusion and Crossing ask the activation policy", FUS, "LiveFusion.prepare", r"can_inject\("),
        ("every claimed hand gets its lobe", HS, "HogwildSession.claim_hands", r"lobe_of\("),
        ("each lane keeps its own history region", HS, "HogwildSession.claim_hands", r"claim_lane\("),
    ]),
    ("L allocates B lanes, B lanes engage big Rs, big Rs spawn workers; calls pass one gate", (SRC + "brains/cognition.py", "CallGate.admit"), [
        ("L's blocks open B lanes as they close", II, "PersonaInferenceInterface.stream.on_token", r"open_b_lane"),
        ("a B lane's blocks reach execution", II, "PersonaInferenceInterface.stream.wrote", r"post\(\"assign\""),
        ("B's blocks are read as they close", II, "PersonaInferenceInterface.stream", r"BlockStream\(\"assign\""),
        ("each task of each B lane opens its own R lane", II, "PersonaInferenceInterface.stream.give", r"LaneState\("),
        ("that lane's round starts at once", II, "PersonaInferenceInterface.stream.begin", r"round\.start\("),
        ("the round starts a big R", SRC + "brains/big_r.py", "BigRound._run", r"self\._start_big\("),
        ("a hand's <spawn> reaches the round", SRC + "brains/big_r.py", "BigRound._start_hand.on_token", r"self\.spawn\("),
        ("only the big R's spawn starts a worker", SRC + "brains/big_r.py", "BigRound.spawn", r"by\.startswith\(BIG\)"),
        ("lane calls are admitted by the gate", II, "PersonaInferenceInterface.stream", r"gate\.admit\("),
        ("L's speech is filtered", II, "PersonaInferenceInterface.stream", r"speech\.feed\("),
    ]),
    ("C scores L's, each B lane's and each big R's allocation", (SRC + "brains/scoring.py", "ScoreLog.add"), [
        ("the turn starts the judging afterwards", II, "PersonaInferenceInterface.stream", r"self\._score_turn\("),
        ("an unseen hand judges", II, "PersonaInferenceInterface._c_judge", r"unseen=True"),
        ("L's allocation is judged", II, "PersonaInferenceInterface._score_turn", r"jobs\.append\(\(\s*\"L\""),
        ("the score is logged with the measurements", II, "PersonaInferenceInterface._score_turn", r"self\.score_log\.add\("),
    ]),
    ("Shared conversation stored once per group", (HS, "HogwildSession.share_prefix"), [
        ("group looks up the session's share_prefix", HG, "run_group_on_session", r"getattr\(session, \"share_prefix\""),
        ("group writes the common prefix once", HG, "run_group_on_session", r"to_thread\(share,"),
    ]),
    ("L speaks first (nothing waits ahead of L)", (HG, "_run_roles_independently"), [
        ("scheduler gives L priority by role name", HS, "HogwildScheduler._first", r"rsplit\(\"\.\", 1\)"),
        ("every request is checked for it", HS, "HogwildScheduler._request", r"self\._first\("),
        ("interface marks L as the priority role", II, "PersonaInferenceInterface.__init__", r"HogwildScheduler\(.*priority_names=\{\"L\"\}"),
    ]),
    ("Private role instructions (peers see generated tokens only)", (HS, "HogwildSession.set_prompt_len"), [
        ("group marks each hand's own prompt as private", HG, "run_group_on_session", r"set_plen\("),
    ]),
    ("B searches memory during the turn, into B's region", (BM, "BMind.feed"), [
        ("box chat starts B's memory feed", ADP, "register_openai_routes.chat_completions", r"mind\.feed\("),
        ("box chat hands B's queue to the group", ADP, "register_openai_routes.chat_completions", r"b_inject=b_queue"),
        ("the caller's queue is forwarded to B's own inbox", II, "PersonaInferenceInterface.stream.forward", r"b_inject\.get\("),
        ("stream routes that inbox to B only", II, "PersonaInferenceInterface.stream", r"inject=\{\"B\": b_local\}"),
        ("per-role loop writes queued memory into that role's region", HG, "_run_roles_independently", r"force\(r, ids"),
    ]),
    ("B's two boards in B's own prompt", (BM, "BMind.boards_text"), [
        ("box chat reads B's boards", ADP, "register_openai_routes.chat_completions", r"mind\.boards_text\("),
        ("boards go into B's role stream", II, "PersonaInferenceInterface.stream", r"mind_prompt\(\"B\", b_fact"),
    ]),
    ("B edits its boards after the turn", (BM, "BMind.edit_boards"), [
        ("after the reply, box chat hands the turn to B", ADP, "register_openai_routes.chat_completions._after", r"mind\.after_turn\("),
        ("B's after-turn runs the board edit", BM, "BMind._after_turn", r"self\.edit_boards\("),
        ("board edit runs on an unseen B hand", ADP, "register_openai_routes.chat_completions._after", r"side_generate\("),
    ]),
    ("Conversation log + embeddings on the box", (BM, "BMind._after_turn"), [
        ("after-turn stores both lines", BM, "BMind._after_turn", r"add_message"),
        ("after-turn embeds them", BM, "BMind._after_turn", r"self\.embedder\.embed\("),
    ]),
    ("Time awareness on the box", (BM, "BMind.time_note"), [
        ("box chat computes the time note", ADP, "register_openai_routes.chat_completions", r"mind\.time_note\("),
        ("time note goes into the shared prompt", II, "PersonaInferenceInterface.stream", r"now=stamp"),
    ]),
    ("Conversation history from the box log", (BM, "BMind.history"), [
        ("box chat prepends the session's history", ADP, "register_openai_routes.chat_completions", r"mind\.history\("),
    ]),
    ("A caller asking for execution gets an R lane led by a big R (/start_lane, lane selector R)",
     (II, "PersonaInferenceInterface.start_lane"), [
        ("the server's lane route starts a lane", SRV, "PersonaServer.web_app.start_lane", r"\.start_lane\("),
        ("a subagent request on the chat route does too", ADP, "register_openai_routes._run_as_lane", r"interface\.start_lane\("),
        ("the lane's round is led by a big R", II, "PersonaInferenceInterface.start_lane", r"BigRound\("),
    ]),
    ("Lane records survive a restart; pause, resume, stop, list", (SRC + "brains/lane_registry.py", "LaneRegistry.create"), [
        ("the server builds the registry", SRV, "PersonaServer.load", r"LaneRegistry\("),
        ("pause saves the lane", II, "PersonaInferenceInterface.pause_lane", r"mark_paused\("),
        ("resume hands it to a new big R", II, "PersonaInferenceInterface.resume_lane", r"_resume_big_r\("),
        ("a finished lane reaches memory", SRV, "PersonaServer.interface.lane_finished", r"mind\.after_turn\("),
    ]),
    ("Only the host, or a key the host knows, gets in", (SRC + "auth.py", "resolve_persona"), [
        ("every route resolves the caller", SRV, "PersonaServer.web_app.auth", r"resolve_persona\("),
        ("a user key is checked with the host", SRC + "auth.py", "resolve_persona", r"resolve_key\("),
    ]),
    ("Serverless worker loads the box and serves it", (SRC + "serverless.py", "create_app"), [
        ("the worker loads the server", SRC + "serverless.py", "create_app.lifespan.initialize", r"server\.load"),
        ("and serves its API", SRC + "serverless.py", "create_app.lifespan.initialize", r"web_app\("),
    ]),
    ("Host tools reach execution only (the host runs them)", (II, "PersonaInferenceInterface.stream"), [
        ("box chat hands them to the turn", ADP, "register_openai_routes.chat_completions", r"interface\.stream\(.*\*\*turn_options"),
        ("the turn limits them to execution", II, "PersonaInferenceInterface.stream", r"restrict_tools\("),
    ]),
    ("V gets a live screen; C gets constraints", (II, "PersonaInferenceInterface.stream"), [
        ("box chat passes V's screen stream", ADP, "register_openai_routes.chat_completions", r"v_fact="),
        ("box chat passes C's constraints stream", ADP, "register_openai_routes.chat_completions", r"c_fact="),
    ]),
    ("Host application: turns, host tools and subagent selector forwarded to the box", (HOST, "Mind.respond"), []),
    ("Interrupt / barge-in reaches the mind", (HOST, "Mind.interrupt"), []),
    ("Voice calls", (VOICE, "CallManager"), []),
    ("Initiative (persona speaks first) runs with the mind on the box", (LIFE, "Initiative.tick"), []),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    rows = []
    for name, (cfile, cfunc), links in FEATURES:
        where = exists(cfile, cfunc)
        if where is None:
            rows.append({"feature": name, "verdict": "MISSING", "code": f"{cfile} {cfunc}", "links": []})
            continue
        out, ok = [], True
        for desc, f, fn, pat in links:
            hit = calls(f, fn, pat)
            out.append({"link": desc, "at": hit})
            ok = ok and hit is not None
        rows.append({"feature": name, "verdict": "WIRED" if ok else "CODE BUT NOT WIRED", "code": where, "links": out})
    for r in rows:
        print(f"{r['verdict']:<19} {r['feature']}   [code: {r['code']}]")
        for l in r["links"]:
            mark = "ok " if l["at"] else "-- "
            print(f"    {mark}{l['link']}" + (f"   ({l['at']})" if l["at"] else "   (LINK MISSING)"))
    n = {v: sum(r["verdict"] == v for r in rows) for v in ("WIRED", "CODE BUT NOT WIRED", "MISSING")}
    print(f"\n{n['WIRED']} wired, {n['CODE BUT NOT WIRED']} code but not wired, {n['MISSING']} missing")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0 if n["WIRED"] == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
