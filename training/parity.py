"""Before training on a model: does the training forward agree with the live engine on it?"""
from __future__ import annotations

import torch

from channel_forward import ChannelModel, Episode

from synax.brains.hogwild_session import HogwildSession


def engine_logits(bundle, ep: Episode) -> torch.Tensor:
    """The receiver's next-word scores from the real HogwildSession (eager path)."""
    t = lambda xs: torch.tensor([xs], device=bundle.device)
    s = HogwildSession(bundle, max_hands=4, hand_cap=768, common_cap=8, n_personas=1, persona_common_cap=768)
    senders, receiver = ep.live[:-1], ep.live[-1]
    try:
        s.claim_hands([r.name for r in ep.live], (1, "*"))
        for h, r in zip((s._name_to_hand[r.name] for r in ep.live), ep.live):
            s._st.tasks[h] = (1, r.lane)
        for f in ep.finished:
            s.claim_hands([f.name], (1, f.lane))
            s.set_prompt_len(f.name, len(f.prompt))
            s.prefill(f.name, t(f.prompt))
            for x in f.output:
                s.step([f.name], t([x]))
            s.remove_hand(f.name)
        for r in ep.live:
            s.set_prompt_len(r.name, len(r.prompt))
        for r in senders:
            s.prefill(r.name, t(r.prompt))
        k = 0
        for _ in range(ep.lead):
            s.step([r.name for r in senders], torch.cat([t([r.output[k]]) for r in senders]))
            k += 1
        got = [s.prefill(receiver.name, t(receiver.prompt))[0]]
        for j in range(len(receiver.output) - 1):
            ids = [t([r.output[k]]) for r in senders] + [t([receiver.output[j]])]
            got.append(s.step([r.name for r in ep.live], torch.cat(ids))[-1])
            k += 1
        return torch.stack(got).float()
    finally:
        handles = s._fusion.handles if s._fusion else []
        s.shutdown()
        for h in handles:
            h.remove()


@torch.no_grad()
def check(bundle, episodes: list[Episode]) -> dict:
    live = [engine_logits(bundle, ep) for ep in episodes]
    channel = ChannelModel(bundle.shared, n_hands=4, cap=768)
    same = total = 0
    gap = []
    try:
        for ep, theirs in zip(episodes, live):
            plan = channel.plan_for(ep)
            mine = channel.logits(plan, plan.receiver_tokens[plan.receiver_prompt - 1:]).float()
            same += int((mine.argmax(-1) == theirs.argmax(-1)).sum())
            total += len(theirs)
            gap.append(float((mine.log_softmax(-1) - theirs.log_softmax(-1)).abs().max(-1).values.median()))
    finally:
        channel.close()
    return {"episodes": len(episodes), "next_words": total, "next_word_agreement": round(same / total, 4),
            "median_logprob_gap": round(sum(gap) / len(gap), 4)}
