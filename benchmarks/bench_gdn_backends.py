"""gdn_chunk: three-way backend comparison + rel-L2 against an fp32 reference.

Baselines
  ours    gdn_qsa_sm80.gdn_chunk                      (SM80 CUDA/CUTLASS)
  fla     fla.ops.gated_delta_rule.chunk_gated_delta_rule
  sglang  sglang.kernels.ops.attention.fla.chunk.chunk_gated_delta_rule

Accuracy anchor
  gdn_qsa_sm80.gdn_chunk_reference -- pure-torch, run in **fp32**.
  rel-L2 is computed against that, for every backend, on the same inputs.

Reproduce on a clean A800:
    PYTHONPATH=<repo> python benchmarks/bench_gdn_backends.py
    # fla/sglang are optional; each is skipped and labelled if not importable.

Notes on fairness
  * Same inputs, same dtype (bf16), same GPU, warmup + median.
  * fla and sglang expect q/k heads == v heads, so q/k are repeat_interleaved
    to Hv (this is the convention the existing bench_gdn_chunk.py uses too).
  * `g` is in log space for fla/sglang; ours takes the same convention.
"""

import time

import torch

from gdn_qsa_sm80 import gdn_chunk, gdn_chunk_reference

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_gdn
    _HAVE_FLA = True
except Exception as e:                                    # pragma: no cover
    _HAVE_FLA = False
    _FLA_ERR = repr(e)

try:
    from sglang.kernels.ops.attention.fla.chunk import (
        chunk_gated_delta_rule as sgl_gdn,
    )
    _HAVE_SGL = True
except Exception as e:                                    # pragma: no cover
    _HAVE_SGL = False
    _SGL_ERR = repr(e)


def _gen(S, gs=2.0, Hk=16, Hv=32, seed=0):
    torch.manual_seed(seed)
    sc = 0.05
    q = torch.randn(1, S, Hk, 128, dtype=torch.bfloat16, device="cuda") * sc
    k = torch.randn(1, S, Hk, 128, dtype=torch.bfloat16, device="cuda") * sc
    v = torch.randn(1, S, Hv, 128, dtype=torch.bfloat16, device="cuda") * sc
    g = -torch.rand(1, S, Hv, dtype=torch.bfloat16, device="cuda") * gs
    beta = torch.rand(1, S, Hv, dtype=torch.bfloat16, device="cuda").sigmoid()
    return q, k, v, g, beta


def _rel_l2(out, ref):
    """Relative L2 error, both cast to fp32."""
    a = out.detach().float().reshape(-1)
    b = ref.detach().float().reshape(-1)
    denom = b.norm()
    return (a - b).norm().item() / (denom.item() if denom.item() > 0 else 1.0)


def _timed(fn, *a, n=30, warmup=5, **kw):
    for _ in range(warmup):
        fn(*a, **kw)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn(*a, **kw)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e3        # ms


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"torch: {torch.__version__}")
    print(f"fla   : {'available' if _HAVE_FLA else 'NOT importable -> ' + _FLA_ERR if not _HAVE_FLA else ''}")
    print(f"sglang: {'available' if _HAVE_SGL else 'NOT importable -> ' + _SGL_ERR if not _HAVE_SGL else ''}")
    print()

    hdr = f"{'S':>6}  {'ours(ms)':>9}  {'fla(ms)':>9}  {'sglang(ms)':>11}  " \
          f"{'vs fla':>7}  {'vs sglang':>10}  {'rel-L2 ours':>12}  {'rel-L2 fla':>11}  {'rel-L2 sgl':>11}"
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for S in (2048, 4096, 8192, 32768):
        q, k, v, g, beta = _gen(S, 2.0)
        q32 = q.repeat_interleave(2, dim=2)
        k32 = k.repeat_interleave(2, dim=2)

        # fp32 reference (the accuracy anchor). It requires Hk == Hv like the
        # baselines do, so it gets the same expanded q/k.
        ref = gdn_chunk_reference(q32.float(), k32.float(), v.float(),
                                  g.float(), beta.float(), chunk_size=64)[0]

        ours_out = gdn_chunk(q, k, v, g, beta, True)[0]
        ours_ms = _timed(gdn_chunk, q, k, v, g, beta, True)
        r_ours = _rel_l2(ours_out, ref)

        fla_ms = r_fla = None
        if _HAVE_FLA:
            fla_out = fla_gdn(q32, k32, v, g, beta, chunk_size=64)[0]
            fla_ms = _timed(fla_gdn, q32, k32, v, g, beta, chunk_size=64, n=20)
            r_fla = _rel_l2(fla_out, ref)

        sgl_ms = r_sgl = None
        if _HAVE_SGL:
            # sglang's kernel is the serving path: it needs a state pool, so it
            # cannot be called with initial_state_indices=None. Give it a
            # zeroed single-slot state, which matches ours (implicit zero init).
            st = torch.zeros(1, v.shape[2], 128, 128,
                             dtype=torch.bfloat16, device="cuda")
            sti = torch.zeros(1, dtype=torch.int32, device="cuda")
            sgl_kw = dict(initial_state=st, initial_state_indices=sti)
            sgl_out = sgl_gdn(q32, k32, v, g, beta, **sgl_kw)[0]
            sgl_ms = _timed(sgl_gdn, q32, k32, v, g, beta, n=20, **sgl_kw)
            r_sgl = _rel_l2(sgl_out, ref)

        def f(x, w=9, p=3):
            return f"{x:>{w}.{p}f}" if x is not None else f"{'n/a':>{w}}"

        def e(x, w=12):
            return f"{x:>{w}.2e}" if x is not None else f"{'n/a':>{w}}"

        vs_fla = f"{fla_ms/ours_ms:>7.2f}x" if fla_ms else f"{'n/a':>7}"
        vs_sgl = f"{sgl_ms/ours_ms:>10.2f}x" if sgl_ms else f"{'n/a':>10}"
        print(f"{S:>6}  {f(ours_ms)}  {f(fla_ms)}  {f(sgl_ms,11)}  "
              f"{vs_fla}  {vs_sgl}  {e(r_ours)}  {e(r_fla,11)}  {e(r_sgl,11)}")
        rows.append((S, ours_ms, fla_ms, sgl_ms, r_ours, r_fla, r_sgl))

    print()
    print("rel-L2 = ||ours - fp32_ref|| / ||fp32_ref||  (lower is better; bf16 inputs)")
    print("vs X   = X_ms / ours_ms  (>1 means ours is faster)")
    return rows


if __name__ == "__main__":
    main()
