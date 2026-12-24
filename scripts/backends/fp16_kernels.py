"""Triton kernels of NVCR's FP16 programs.

Tensors are [channels, columns]: a column is one position of the picture, rows of positions follow each other, and
consecutive channels are a stride apart. Products accumulate in FP16, which consumer GPUs do at twice the FP32 rate;
bias, activation, residuals and scale are applied in FP32."""
import triton
import triton.language as tl


@triton.jit
def wsilu(x):
    return x / (1. + tl.exp(-4. * x))


@triton.jit
def conv1x1(w_ptr, x_ptr, b_ptr, r_ptr, s_ptr, q_ptr, out_ptr, O, K, N, SX, SR, SS, SO, K1, NEXT,
            PAIR: tl.constexpr, ACT: tl.constexpr, CHUNKS: tl.constexpr, RES: tl.constexpr, SCALE: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """out = (sum over CHUNKS of act(w x + b) + r + s) q. With CHUNKS > 1, w and b hold CHUNKS groups of O rows.

    With PAIR, x is two tensors with the same stride: input channels from K1 on lie NEXT elements further on."""
    om = tl.program_id(0) * BM + tl.arange(0, BM)
    on = tl.program_id(1) * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    mo = om < O
    mn = on[None, :] < N
    a0 = tl.zeros((BM, BN), dtype=tl.float16)
    a1 = tl.zeros((BM, BN), dtype=tl.float16)
    a2 = tl.zeros((BM, BN), dtype=tl.float16)
    a3 = tl.zeros((BM, BN), dtype=tl.float16)
    for k0 in tl.range(0, K, BK):
        k = k0 + ok
        mw = mo[:, None] & (k[None, :] < K)
        base = x_ptr
        if PAIR:
            base += (k0 >= K1) * NEXT
        x = tl.load(base + k[:, None] * SX + on[None, :], mask=(k[:, None] < K) & mn, other=0.)
        a0 = tl.dot(tl.load(w_ptr + om[:, None] * K + k[None, :], mask=mw, other=0.), x, a0, out_dtype=tl.float16)
        if CHUNKS > 1:
            a1 = tl.dot(tl.load(w_ptr + (om[:, None] + O) * K + k[None, :], mask=mw, other=0.), x, a1, out_dtype=tl.float16)
        if CHUNKS > 2:
            a2 = tl.dot(tl.load(w_ptr + (om[:, None] + 2 * O) * K + k[None, :], mask=mw, other=0.), x, a2, out_dtype=tl.float16)
            a3 = tl.dot(tl.load(w_ptr + (om[:, None] + 3 * O) * K + k[None, :], mask=mw, other=0.), x, a3, out_dtype=tl.float16)
    r = a0.to(tl.float32) + tl.load(b_ptr + om, mask=mo, other=0.).to(tl.float32)[:, None]
    if ACT:
        r = wsilu(r)
    if CHUNKS > 1:
        r += wsilu(a1.to(tl.float32) + tl.load(b_ptr + O + om, mask=mo, other=0.).to(tl.float32)[:, None])
    if CHUNKS > 2:
        r += wsilu(a2.to(tl.float32) + tl.load(b_ptr + 2 * O + om, mask=mo, other=0.).to(tl.float32)[:, None])
        r += wsilu(a3.to(tl.float32) + tl.load(b_ptr + 3 * O + om, mask=mo, other=0.).to(tl.float32)[:, None])
    m = mo[:, None] & mn
    if RES > 0:
        r += tl.load(r_ptr + om[:, None] * SR + on[None, :], mask=m, other=0.).to(tl.float32)
    if RES > 1:
        r += tl.load(s_ptr + om[:, None] * SS + on[None, :], mask=m, other=0.).to(tl.float32)
    if SCALE:
        r *= tl.load(q_ptr + om, mask=mo, other=0.).to(tl.float32)[:, None]
    tl.store(out_ptr + om[:, None] * SO + on[None, :], r.to(tl.float16), mask=m)

