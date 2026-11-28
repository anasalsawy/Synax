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
that share that kv-head. Pass 2 (torch, fixed shapes): combines the R partials
per row exactly like a split-K flash-decoding reduce.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # noqa: BLE001 -- CPU/laptop: callers fall back to the dense path
    HAVE_TRITON = False


if HAVE_TRITON:
    @triton.jit
    def _seg_partial(
        QR, K, V, START, SEGLEN, M_OUT, L_OUT, ACC_OUT,
        stride_qb, stride_qr, stride_qh,
        stride_kh, stride_kl,
        stride_sb,
        stride_mb, stride_mk, stride_mr,
        stride_ab, stride_ak, stride_ar, stride_ag,
        scale,
        G: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr,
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
            return
        s0 = tl.load(START + b * stride_sb + r)
        # the G query heads that share kv-head kh, rotated for region r
        q = tl.load(QR + b * stride_qb + r * stride_qr + (kh * G + offs_g)[:, None] * stride_qh
                    + offs_d[None, :]).to(tl.float32)
        m_i = tl.full((G,), float("-inf"), tl.float32)
        l_i = tl.zeros((G,), tl.float32)
        acc = tl.zeros((G, D), tl.float32)
        for j in range(0, n, BLOCK_N):
            offs_n = j + tl.arange(0, BLOCK_N)
            valid = offs_n < n
            kp = K + kh * stride_kh + (s0 + offs_n)[:, None] * stride_kl + offs_d[None, :]
            kblk = tl.load(kp, mask=valid[:, None], other=0.0).to(tl.float32)
            s = tl.dot(q, tl.trans(kblk)) * scale                       # [G, BLOCK_N]
            s = tl.where(valid[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp(s - m_new[:, None])
            alpha = tl.exp(m_i - m_new)
            vp = V + kh * stride_kh + (s0 + offs_n)[:, None] * stride_kl + offs_d[None, :]
            vblk = tl.load(vp, mask=valid[:, None], other=0.0).to(tl.float32)
            acc = acc * alpha[:, None] + tl.dot(p, vblk)
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_new
        tl.store(m_ptr, m_i)
        tl.store(l_ptr, l_i)
        tl.store(acc_ptr, acc)


def seg_attend(qr: torch.Tensor, k: torch.Tensor, v: torch.Tensor, start: torch.Tensor,
               seglen: torch.Tensor, scale: float, *, block_n: int = 64) -> torch.Tensor:
    """See module docstring. Returns [B, H, D] in qr's dtype."""
    B, R, H, D = qr.shape
    Hkv = k.shape[0]
    G = H // Hkv
    m = torch.empty((B, Hkv, R, G), device=qr.device, dtype=torch.float32)
    lsum = torch.empty_like(m)
    acc = torch.empty((B, Hkv, R, G, D), device=qr.device, dtype=torch.float32)
    qr = qr.contiguous()
    _seg_partial[(B, Hkv, R)](
        qr, k, v, start, seglen, m, lsum, acc,
        qr.stride(0), qr.stride(1), qr.stride(2),
        k.stride(0), k.stride(1),
        seglen.stride(0),
        m.stride(0), m.stride(1), m.stride(2),
        acc.stride(0), acc.stride(1), acc.stride(2), acc.stride(3),
        scale, G=G, D=D, BLOCK_N=block_n,
    )
    # combine the per-region partials (split-K reduce); fully hidden regions
    # contribute m=-inf, l=0 and drop out
    m_max = m.max(dim=2, keepdim=True).values                          # [B,Hkv,1,G]
    w = torch.exp(m - m_max)
    w = torch.where(torch.isfinite(m), w, torch.zeros_like(w))
    l_tot = (lsum * w).sum(dim=2)                                       # [B,Hkv,G]
    out = (acc * w[..., None]).sum(dim=2) / l_tot[..., None]            # [B,Hkv,G,D]
    return out.reshape(B, H, D).to(qr.dtype)


def dense_reference(qr, k, v, start, seglen, scale):
    """The same attention computed the slow, obvious way (for verification)."""
    B, R, H, D = qr.shape
    Hkv = k.shape[0]
    G = H // Hkv
    out = torch.empty((B, H, D), device=qr.device, dtype=torch.float32)
    for b in range(B):
        ks, vs, qs = [], [], []
        for r in range(R):
            n = int(seglen[b, r])
            if n == 0:
                continue
            s0 = int(start[b, r])
            ks.append(k[:, s0:s0 + n].float())
            vs.append(v[:, s0:s0 + n].float())
            qs.append((r, n))
        scores = []
        for (r, n), kk in zip(qs, ks):
            q = qr[b, r].float().view(Hkv, G, D)
            scores.append(torch.einsum("hgd,hld->hgl", q, kk) * scale)
        p = torch.softmax(torch.cat(scores, -1), -1)
        vv = torch.cat(vs, 1)
        out[b] = torch.einsum("hgl,hld->hgd", p, vv).reshape(H, D)
    return out.to(qr.dtype)
