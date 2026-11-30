"""The scheduler never makes a hand wait longer than it must: prompts are read
piece by piece between the other hands' steps."""
import asyncio
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from synax.brains.hogwild_session import HogwildScheduler  # noqa: E402


class Session:
    """Records the order of the model calls; the next word is the last id + 1."""

    def __init__(self, piece=4, fail=None):
        self.calls, self.piece, self.fail = [], piece, fail

    def prompt_pieces(self, ids):
        return list(torch.split(ids, self.piece, dim=1))

    def prefill_piece(self, name, ids):
        if name == self.fail:
            raise RuntimeError("does not fit")
        self.calls.append(("read", name, ids.shape[1]))
        return torch.nn.functional.one_hot((ids[:, -1] + 1) % 100, 100).float()

    def step(self, names, cur):
        self.calls.append(("step", tuple(names)))
        return torch.nn.functional.one_hot((cur[:, 0] + 1) % 100, 100).float()


def run(session, body, **kw):
    async def main():
        s = HogwildScheduler(session, priority_names={"L"}, **{"debounce_s": 0.002, **kw})
        s.start()
        try:
            return await asyncio.wait_for(body(s), 20)
        finally:
            await s.stop()
    return asyncio.run(main())


def ids(n, start=0):
    return torch.arange(start, start + n)[None]


async def write(s, name, words, first):
    out = [first]
    for _ in range(words):
        out.append(await s.request_step(name, torch.tensor([[out[-1]]])))
    return out


def test_hands_keep_writing_while_a_long_prompt_is_read():
    session = Session()

    async def body(s):
        b = await s.request_prefill("t.dim1", ids(4))
        writing = asyncio.create_task(write(s, "t.dim1", 12, b))
        await asyncio.sleep(0)
        c = await s.request_prefill("t.C", ids(40))
        return c, await writing

    c, words = run(session, body)
    assert c == 40 and words == list(range(4, 17))
    reads = [i for i, call in enumerate(session.calls) if call[:2] == ("read", "t.C")]
    between = [session.calls[a + 1:b] for a, b in zip(reads, reads[1:])]
    assert len(reads) == 10 and any(("step", ("t.dim1",)) in x for x in between)
    assert sum(("step", ("t.dim1",)) in x for x in between) >= 8


def test_the_speakers_prompt_is_read_first_and_other_prompts_take_turns():
    session = Session()

    async def body(s):
        return await asyncio.gather(s.request_prefill("t.dim1", ids(12)), s.request_prefill("t.C", ids(12)),
                                    s.request_prefill("t.L", ids(12)))

    assert run(session, body) == [12, 12, 12]
    order = [c[1] for c in session.calls]
    assert order[0] == "t.L"
    assert order.index("t.C") < len(order) - 1 - order[::-1].index("t.dim1")  # not one after the other
    last = {n: len(order) - 1 - order[::-1].index(n) for n in ("t.dim1", "t.C", "t.L")}
    assert last["t.L"] == min(last.values())


def test_hands_that_write_together_share_a_step_without_waiting_the_whole_debounce():
    session = Session()

    async def body(s):
        async def one(name):
            first = await s.request_prefill(name, ids(3))
            return await write(s, name, 20, first)
        started = asyncio.get_event_loop().time()
        await asyncio.gather(one("t.dim1"), one("t.C"))
        return asyncio.get_event_loop().time() - started

    took = run(session, body, debounce_s=0.2)
    steps = [c for c in session.calls if c[0] == "step"]
    assert len(steps) <= 22 and sum(len(c[1]) == 2 for c in steps) >= 18
    assert took < 20 * 0.2 / 2  # it went as soon as both had asked


def test_one_failed_prompt_and_one_abandoned_prompt_stop_nobody_else():
    session = Session(fail="t.V")

    async def body(s):
        gone = asyncio.create_task(s.request_prefill("t.r1", ids(4000)))
        bad = asyncio.create_task(s.request_prefill("t.V", ids(8)))
        good = asyncio.create_task(s.request_prefill("t.dim1", ids(24)))
        await asyncio.sleep(0.02)
        gone.cancel()
        assert await good == 24
        results = await asyncio.gather(bad, gone, return_exceptions=True)
        return results

    bad, gone = run(session, body)
    assert isinstance(bad, RuntimeError) and isinstance(gone, asyncio.CancelledError)
    assert sum(c[2] for c in session.calls if c[1] == "t.r1") < 4000
