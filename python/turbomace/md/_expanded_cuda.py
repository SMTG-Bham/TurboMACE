"""Optional CUDA kernel for small temperature ladders."""

# Triton before 3.4 resolves names in a kernel only among the globals of its module.
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def softplus(x):
    return tl.maximum(x, 0.0) + libdevice.log1p(libdevice.exp(-tl.abs(x)))


@triton.jit
def thermal(
    U,
    A,
    DF,
    KT,
    LOG_N,
    V,
    DU,
    COUNT,
    RCT,
    STEP,
    END,
    PACE,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per walker. All lanes read the pre-deposition estimator.
    j = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    idx = j * N + i
    kt = tl.load(KT)
    a = tl.load(A + idx, i < N, 0.0)
    df = tl.load(DF + idx, i < N, -float("inf"))
    logits = df / kt - a * tl.load(U + j)
    peak = tl.max(logits, 0)
    w = libdevice.exp(logits - peak)
    total = tl.sum(w, 0)
    bias = kt * (tl.load(LOG_N + j) - (peak + libdevice.log(total)))
    tl.store(V + j, bias)
    tl.store(DU + j, kt * tl.sum(w * a, 0) / total)

    count = tl.load(COUNT + j)
    if END + count * PACE == tl.load(STEP):
        rct = tl.load(RCT + j)
        arg = (bias - rct) / kt - libdevice.log(count)
        inc = softplus(arg)
        tl.store(DF + idx, df + kt * (inc - softplus(logits + arg)), i < N)
        tl.store(RCT + j, rct + kt * (inc - libdevice.log1p(1.0 / count)))
        tl.store(COUNT + j, count + 1)
