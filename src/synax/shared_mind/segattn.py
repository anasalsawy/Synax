"""Segment attention for one decode step (T=1) over SharedAttention's regions.

The math is exactly _static_attend's: every row (hand) attends over the
regions it can see; each region is read with the query rotated by that row's
offset for that region (RoPE is relative), and one softmax runs over all the
row's visible tokens. The difference is what gets READ: _static_attend scores
every slot of the preallocated buffer and masks the unused ones, so a step
costs O(capacity); this kernel walks only the tokens actually written in each
visible region, so a step costs O(tokens in use). Region lengths live in a
tensor, so the same kernel launch replays inside a CUDA graph while regions
grow.

Layout:
  qr      [B, R, H, D]   the step's query, rotated per (row, region)
  k, v    [Hkv, L, D]    the shared per-layer buffers (keys stored pre-rotated
                         by their index inside their region)
  start   [B, R] int32   where row b's visible part of region r starts
  seglen  [B, R] int32   how many tokens of region r row b sees (0 = hidden)
Output    [B, H, D]

Pass 1 (Triton): one program per (row, kv-head, region) computes a partial
softmax (running max, running sum, weighted value sum) for the G query heads
that share that kv-head, adding any directed-attention bias to the marked
tokens and summing the probability on each marked span. Pass 2 (torch, fixed
shapes): combines the R partials per row exactly like a split-K flash-decoding
reduce -- as two pools when a gate limits what the peers' regions may take
(unified.gated_softmax), since a region is wholly a peer's or wholly not.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # noqa: BLE001 -- CPU/laptop: callers fall back to the dense path
    HAVE_TRITON = False


J_MAX = 8  # marked spans per region (a target holds at most this many signals)
# How the kernel multiplies on tensor cores. Left to itself Triton rounds float32 to TF32 on NVIDIA
# GPUs (about three decimal digits), which the check below refuses; these two keep float32 accuracy.
# self_check keeps the first one that passes on this device.
PRECISIONS = ("tf32x3", "ieee")
_precision = PRECISIONS[0]

if HAVE_TRITON:
    J_PAD = tl.constexpr(J_MAX)

    @triton.jit
    def _seg_partial(
        QR, K, V, START, SEGLEN, M_OUT, L_OUT, ACC_OUT,
        LO, HI, BETA, SPAN_OUT,
        stride_xb, stride_xr, stride_pb, stride_pk, stride_pr, stride_pj,
        stride_qb, stride_qr, stride_qh,
        stride_kh, stride_kl,
        stride_sb,
        stride_mb, stride_mk, stride_mr,
        stride_ab, stride_ak, stride_ar, stride_ag,
        scale,
        G: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr, J: tl.constexpr, PREC: tl.constexpr,
    ):
        b = tl.program_id(0)
        kh = tl.program_id(1)
        r = tl.program_id(2)
        n = tl.load(SEGLEN + b * stride_sb + r)
        offs_g = tl.arange(0, G)
        offs_d = tl.arange(0, D)
        m_ptr = M_OUT + b * stride_mb + kh * stride_mk + r * stride_mr + offs_g
        l_ptr = L_OUT + b * stride_mb + kh * stride_mk + r * stride_mr + offs_g
        acc_ptr = (ACC_OUT + b * stride_ab + kh * stride_ak + r * stride_ar
                   + offs_g[:, None] * stride_ag + offs_d[None, :])
        if n == 0:
            tl.store(m_ptr, tl.full((G,), float("-inf"), tl.float32))
            tl.store(l_ptr, tl.zeros((G,), tl.float32))
            tl.store(acc_ptr, tl.zeros((G, D), tl.float32))
            for i in tl.static_range(J):
                tl.store(SPAN_OUT + b * stride_pb + kh * stride_pk + r * stride_pr + i * stride_pj + offs_g,
                         tl.zeros((G,), tl.float32))
            return
        s0 = tl.load(START + b * stride_sb + r)
        # the G query heads that share kv-head kh, rotated for region r
        q = tl.load(QR + b * stride_qb + r * stride_qr + (kh * G + offs_g)[:, None] * stride_qh
                    + offs_d[None, :]).to(tl.float32)
        m_i = tl.full((G,), float("-inf"), tl.float32)
        l_i = tl.zeros((G,), tl.float32)
        acc = tl.zeros((G, D), tl.float32)
        # probability on each marked span, one running sum per span
        offs_j = tl.arange(0, J_PAD)
        used = offs_j < J
        spans = tl.zeros((G, J_PAD), tl.float32)
        lo = tl.load(LO + b * stride_xb + r * stride_xr + offs_j, mask=used, other=0)
        hi = tl.load(HI + b * stride_xb + r * stride_xr + offs_j, mask=used, other=0)
        beta = tl.load(BETA + b * stride_xb + r * stride_xr + offs_j, mask=used, other=0.0)
        for j in range(0, n, BLOCK_N):
            offs_n = j + tl.arange(0, BLOCK_N)
            valid = offs_n < n
            kp = K + kh * stride_kh + (s0 + offs_n)[:, None] * stride_kl + offs_d[None, :]
            kblk = tl.load(kp, mask=valid[:, None], other=0.0).to(tl.float32)
            s = tl.dot(q, tl.trans(kblk), input_precision=PREC) * scale  # [G, BLOCK_N]
            if J > 0:
                inside = (offs_n[:, None] >= lo[None, :]) & (offs_n[:, None] < hi[None, :])
                s = s + tl.sum(tl.where(inside, beta[None, :], 0.0), 1)[None, :]
            s = tl.where(valid[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp(s - m_new[:, None])
            alpha = tl.exp(m_i - m_new)
            vp = V + kh * stride_kh + (s0 + offs_n)[:, None] * stride_kl + offs_d[None, :]
            vblk = tl.load(vp, mask=valid[:, None], other=0.0).to(tl.float32)
            acc = acc * alpha[:, None] + tl.dot(p, vblk, input_precision=PREC)
            l_i = l_i * alpha + tl.sum(p, 1)
            if J > 0:
                spans = spans * alpha[:, None] + tl.dot(p, inside.to(tl.float32), input_precision=PREC)
            m_i = m_new
        tl.store(m_ptr, m_i)
        tl.store(l_ptr, l_i)
        tl.store(acc_ptr, acc)
        for i in tl.static_range(J):
            tl.store(SPAN_OUT + b * stride_pb + kh * stride_pk + r * stride_pr + i * stride_pj + offs_g,
                     tl.sum(tl.where(offs_j[None, :] == i, spans, 0.0), 1))


def seg_attend(qr: torch.Tensor, k: torch.Tensor, v: torch.Tensor, start: torch.Tensor,
               seglen: torch.Tensor, scale: float, *, block_n: int = 64, theirs: torch.Tensor | None = None,
               limit: torch.Tensor | None = None, spans: tuple | None = None, masses: bool = False,
               precision: str | None = None):
    """See module docstring. Returns [B, H, D] in qr's dtype.

    theirs [B, R] bool and limit [B]: those regions together take at most that share.
    spans: (lo, hi, beta), each [B, R, J_MAX]: tokens lo..hi of a visible segment get ``beta``
    added to their score. masses: also return (region [B, R], span [B, R, J_MAX]) probability,
    averaged over heads."""
    B, R, H, D = qr.shape
    Hkv = k.shape[0]
    G = H // Hkv
    m = torch.empty((B, Hkv, R, G), device=qr.device, dtype=torch.float32)
    lsum = torch.empty_like(m)
    acc = torch.empty((B, Hkv, R, G, D), device=qr.device, dtype=torch.float32)
    J = J_MAX if spans is not None else 0
    if spans is None:
        lo = hi = seglen.new_zeros((1, 1, 1))
        beta = m.new_zeros((1, 1, 1))
    else:
        lo, hi, beta = (x.contiguous() for x in spans)
    span = torch.zeros((B, Hkv, R, max(J, 1), G), device=qr.device, dtype=torch.float32)
    qr = qr.contiguous()
    _seg_partial[(B, Hkv, R)](
        qr, k, v, start, seglen, m, lsum, acc, lo, hi, beta, span,
        lo.stride(0), lo.stride(1),
        span.stride(0), span.stride(1), span.stride(2), span.stride(3),
        qr.stride(0), qr.stride(1), qr.stride(2),
        k.stride(0), k.stride(1),
        seglen.stride(0),
        m.stride(0), m.stride(1), m.stride(2),
        acc.stride(0), acc.stride(1), acc.stride(2), acc.stride(3),
        scale, G=G, D=D, BLOCK_N=block_n, J=J, PREC=precision or _precision,
    )
    away = torch.full_like(m, float("-inf"))
    seen = torch.isfinite(m)

    def pool(which):
        """One softmax over the regions in ``which``: (its max, log total, mean value, per-region share)."""
        mine = torch.where(which & seen, m, away)
        top = mine.max(dim=2, keepdim=True).values                       # [B,Hkv,1,G]
        some = torch.isfinite(top)
        top = torch.where(some, top, torch.zeros_like(top))
        w = torch.where(which & seen, torch.exp(m - top), torch.zeros_like(m))
        total = (lsum * w).sum(dim=2).clamp_min(1e-30)                  # [B,Hkv,G]
        mean = (acc * w[..., None]).sum(dim=2) / total[..., None]
        return top[:, :, 0], some[:, :, 0], total, mean, w

    if theirs is None:
        _, _, total, out, w = pool(torch.ones_like(seen))
        weight = w / total[:, :, None]                                   # per region: factor on its sums
    else:
        peers = theirs[:, None, :, None].expand_as(seen)
        top_a, _, sum_a, out_a, w_a = pool(~peers)
        top_b, some, sum_b, out_b, w_b = pool(peers)
        natural = torch.sigmoid(top_b - top_a + torch.log(sum_b) - torch.log(sum_a))
        share = torch.where(some, torch.minimum(natural, limit[:, None, None].to(natural.dtype)),
                            torch.zeros_like(natural))
        out = (1 - share[..., None]) * out_a + share[..., None] * out_b
        weight = (w_a * ((1 - share) / sum_a)[:, :, None] + w_b * (share / sum_b)[:, :, None])
    out = out.reshape(B, H, D).to(qr.dtype)
    if not masses:
        return out
    region = (lsum * weight).mean(dim=(1, 3))                            # [B, R]
    per_span = (span * weight[:, :, :, None]).mean(dim=(1, 4))           # [B, R, J]
    return out, region, per_span


def dense_reference(qr, k, v, start, seglen, scale, *, theirs=None, limit=None, spans=None, masses=False):
    """The same attention computed the slow, obvious way (for verification)."""
    from .unified import gated_softmax
    B, R, H, D = qr.shape
    Hkv = k.shape[0]
    G = H // Hkv
    out = torch.zeros((B, H, D), device=qr.device, dtype=torch.float32)
    region = torch.zeros((B, R), device=qr.device)
    per_span = torch.zeros((B, R, J_MAX), device=qr.device)
    for b in range(B):
        scores, values, where = [], [], []
        col = 0
        for r in range(R):
            n = int(seglen[b, r])
            if n == 0:
                continue
            s0 = int(start[b, r])
            q = qr[b, r].float().view(Hkv, G, D)
            part = torch.einsum("hgd,hld->hgl", q, k[:, s0:s0 + n].float()) * scale
            marked = []
            if spans is not None:
                for j in range(J_MAX):
                    a, z = int(spans[0][b, r, j]), min(int(spans[1][b, r, j]), n)
                    if a < z:
                        part[..., a:z] += spans[2][b, r, j]
                        marked.append((j, a, z))
            scores.append(part)
            values.append(v[:, s0:s0 + n].float())
            where.append((r, col, n, marked))
            col += n
        logits = torch.cat(scores, -1)
        if theirs is None:
            p = torch.softmax(logits, -1)
        else:
            columns = torch.cat([theirs[b, r].expand(n) for r, _, n, _ in where])
            p = gated_softmax(logits, columns, limit[b].reshape(1).float())
        out[b] = torch.einsum("hgl,hld->hgd", p, torch.cat(values, 1)).reshape(H, D)
        for r, c, n, marked in where:
            region[b, r] = p[..., c:c + n].sum(-1).mean()
            for j, a, z in marked:
                per_span[b, r, j] = p[..., c + a:c + z].sum(-1).mean()
    out = out.to(qr.dtype)
    return (out, region, per_span) if masses else out


def self_check(device, scale: float = 0.35, *, tolerance: float = 1e-4) -> float:
    """Run the kernel against the slow computation on random data, with a gate
    and marked spans. Returns the largest difference; raises if it is too large."""
    g = torch.Generator().manual_seed(0)
    B, R, H, D, Hkv, L = 3, 4, 8, 64, 2, 256
    qr = torch.randn((B, R, H, D), generator=g).to(device)
    k = torch.randn((Hkv, L, D), generator=g).to(device)
    v = torch.randn((Hkv, L, D), generator=g).to(device)
    start = torch.tensor([[0, 64, 128, 192]] * B, dtype=torch.int32, device=device)
    seglen = torch.tensor([[37, 0, 61, 9], [3, 64, 1, 0], [50, 20, 0, 0]], dtype=torch.int32, device=device)
    theirs = torch.tensor([[False, True, True, False], [False, True, False, True], [False] * 4], device=device)
    limit = torch.tensor([0.1, 0.6, 0.3], device=device)
    lo = torch.zeros((B, R, J_MAX), dtype=torch.int32, device=device)
    hi = torch.zeros_like(lo)
    beta = torch.zeros((B, R, J_MAX), device=device)
    lo[0, 2, 0], hi[0, 2, 0], beta[0, 2, 0] = 5, 17, 2.0
    lo[0, 2, 1], hi[0, 2, 1], beta[0, 2, 1] = 11, 40, 1.0
    lo[1, 1, 3], hi[1, 1, 3], beta[1, 1, 3] = 60, 64, 4.0
    kw = dict(theirs=theirs, limit=limit, spans=(lo, hi, beta), masses=True)
    want = dense_reference(qr, k, v, start, seglen, scale, **kw)
    want_plain = dense_reference(qr, k, v, start, seglen, scale)
    global _precision
    tried = {}
    for precision in PRECISIONS:
        try:
            got = seg_attend(qr, k, v, start, seglen, scale, block_n=32, precision=precision, **kw)
            plain = (seg_attend(qr, k, v, start, seglen, scale, block_n=32, precision=precision)
                     - want_plain).abs().max()
        except Exception as exc:  # noqa: BLE001 -- this device cannot compile it: try the next
            tried[precision] = repr(exc)[:200]
            continue
        worst = max([float((a - b).abs().max()) for a, b in zip(got, want)] + [float(plain)])
        if worst < tolerance:
            _precision = precision
            return worst
        tried[precision] = worst
    raise RuntimeError(f"segment attention differs from the dense computation: {tried}")
