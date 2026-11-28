"""Box-side mind: store, boards, B's memory feed (no GPU; hash embedder)."""
import asyncio

import pytest

from synax.brain.bmind import BMind, apply_ops, render_board, _parse_ops
from synax.brain.embed import LocalEmbedder
from synax.brain.store import Store


def _mind(tmp_path):
    return BMind(Store(tmp_path), LocalEmbedder(model_name="hash"))


def test_board_ops_edit_in_place_and_never_flatten():
    b = apply_ops({}, [{"op": "set", "path": "preferences.coffee", "value": "oat flat white"},
                       {"op": "set", "path": "people.sister", "value": "Lina"}])
    assert b == {"preferences": {"coffee": "oat flat white"}, "people": {"sister": "Lina"}}
    b2 = apply_ops(b, [{"op": "set", "path": "preferences", "value": "x"},   # would wipe a section
                       {"op": "delete", "path": "people.sister"},
                       {"op": "bogus", "path": "a"}, "junk"])
    assert b2 == {"preferences": {"coffee": "oat flat white"}, "people": {}}
    assert render_board(b) == ["people.sister: Lina", "preferences.coffee: oat flat white"]


def test_board_revision_guard(tmp_path):
    s = Store(tmp_path)
    assert s.board(1, "personal") == ({}, 0)
    assert s.put_board(1, "personal", {"a": "1"}, expected_revision=0) == 1
    with pytest.raises(RuntimeError):
        s.put_board(1, "personal", {"a": "2"}, expected_revision=0)   # stale writer loses
    assert s.board(2, "personal") == ({}, 0)                           # personas never mix


def test_search_is_scoped_and_ranked(tmp_path):
    m = _mind(tmp_path)

    async def run():
        m.after_turn(1, "c", "My dog is called Biscuit and he loves the beach", "What a lovely name!")
        m.after_turn(2, "c", "My dog is called Rex", "Nice")
        await asyncio.gather(*m._bg)
        model, vec = await m.embedder.embed_one("what's my dog's name", query=True)
        hits = m.store.search(1, "what's my dog's name", query_vec=vec, emb_model=model)
        assert hits and "Biscuit" in hits[0]["text"]
        assert all("Rex" not in h["text"] for h in hits)
    asyncio.run(run())


def test_feed_puts_new_memories_on_queue_only(tmp_path):
    m = _mind(tmp_path)

    async def run():
        m.after_turn(1, "c", "I'm training for the Lisbon marathon in March", "Great goal")
        await asyncio.gather(*m._bg)
        q, done = asyncio.Queue(), asyncio.Event()
        await m.feed(1, "how is my marathon training going?", q, done=done)
        blocks = []
        while not q.empty():
            blocks.append(q.get_nowait())
        assert blocks and "Lisbon marathon" in blocks[0]
        assert sum(b.count("Lisbon marathon") for b in blocks) == 1   # no repeats across passes
    asyncio.run(run())


def test_boards_text_and_edit_flow(tmp_path):
    m = _mind(tmp_path)

    async def gen(prompt):
        assert "Latest exchange" in prompt
        return ('[{"op":"set","board":"personal","path":"identity.timezone","value":"America/New_York"},'
                '{"op":"set","board":"execution","path":"projects.bakery_site.status","value":"drafting"}]')

    async def run():
        n = await m.edit_boards(1, "I'm in New York, building my bakery site", "Sounds good", gen)
        assert n == 2
        text = m.boards_text(1)
        assert "identity.timezone: America/New_York" in text and "projects.bakery_site.status: drafting" in text
        assert "Current time for them" in m.time_note(1)
    asyncio.run(run())


def test_parse_ops_tolerates_prose():
    assert _parse_ops('Sure: [{"op":"set","board":"personal","path":"a","value":"b"}] done') == [
        {"op": "set", "board": "personal", "path": "a", "value": "b"}]
    assert _parse_ops("no json here") == []
