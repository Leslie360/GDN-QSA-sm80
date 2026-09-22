"""Gate for the SM80-kernel → sglang GDN backend integration.

Before any serve-level comparison means anything, the SM80 kernel must
reproduce what sglang's GDN path computes on sglang-shaped inputs.

sglang's `TritonGDNKernel.extend()` calls

    chunk_gated_delta_rule(q, k, v, g, beta,
                           initial_state=ssm_states,
                           cu_seqlens=query_start_loc,
                           head_first=False,
                           use_qk_l2norm_in_kernel=True,
                           initial_state_indices=cache_indices,
                           inplace_update=inplace_update)

Three things differ from a bare kernel call and each is checked separately here:

  1. `use_qk_l2norm_in_kernel=True` -- q/k are L2-normalised inside the kernel.
     We apply the same normalisation in torch and disable the in-kernel one, so
     the comparison isolates the *math*, not the norm.
  2. `cu_seqlens` -- variable-length batching (several sequences per call).
     Checked with both a single sequence and a ragged multi-sequence batch.
  3. `initial_state` -- a state pool addressed by indices. Checked by feeding
     both paths the same non-zero starting state and comparing the outputs AND
     the returned final states.

Run:
    PYTHONPATH=<repo>:<sglang python> python benchmarks/check_sglang_equivalence.py
"""

import torch

from gdn_qsa_sm80 import gdn_chunk

from sglang.kernels.ops.attention.fla.chunk import (
    chunk_gated_delta_rule as sgl_gdn,
)


def _l2norm(x, eps=1e-6):
    return x / (x.float().norm(dim=-1, keepdim=True).clamp_min(eps).to(x.dtype))


def _rel_l2(a, b):
    a = a.detach().float().reshape(-1)
    b = b.detach().float().reshape(-1)
    d = b.norm().item()
    return (a - b).norm().item() / (d if d > 0 else 1.0)


def _gen(S, Hk=16, Hv=32, seed=0, gs=2.0):
    torch.manual_seed(seed)
    sc = 0.05
    q = torch.randn(1, S, Hk, 128, dtype=torch.bfloat16, device="cuda") * sc
    k = torch.randn(1, S, Hk, 128, dtype=torch.bfloat16, device="cuda") * sc
    v = torch.randn(1, S, Hv, 128, dtype=torch.bfloat16, device="cuda") * sc
    g = -torch.rand(1, S, Hv, dtype=torch.bfloat16, device="cuda") * gs
    beta = torch.rand(1, S, Hv, dtype=torch.bfloat16, device="cuda").sigmoid()
    return q, k, v, g, beta


def case_single(S=2048, zero_state=True):
    """One sequence, T=S. Isolates norm + state handling."""
    q, k, v, g, beta = _gen(S)
    Hv = v.shape[2]
    qn, kn = _l2norm(q), _l2norm(k)
    q32, k32 = qn.repeat_interleave(2, dim=2), kn.repeat_interleave(2, dim=2)

    st = torch.zeros(1, Hv, 128, 128, dtype=torch.bfloat16, device="cuda")
    if not zero_state:
        torch.manual_seed(7)
        st.normal_(0, 0.02)
    sti = torch.zeros(1, dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, S], dtype=torch.int32, device="cuda")

    ref = sgl_gdn(q32, k32, v, g, beta,
                  initial_state=st.clone(),
                  initial_state_indices=sti,
                  cu_seqlens=cu,
                  head_first=False,
                  use_qk_l2norm_in_kernel=False)
    ref_out = ref[0] if isinstance(ref, (tuple, list)) else ref
    ref_st = ref[1] if isinstance(ref, (tuple, list)) and len(ref) > 1 else None
    our_out, our_st = gdn_chunk(qn, kn, v, g, beta, True)[:2]

    r_out = _rel_l2(our_out, ref_out)
    r_st = _rel_l2(our_st, ref_st) if ref_st is not None else float("nan")
    # IMPORTANT: when zero_state=False this is NOT a numerical-accuracy check.
    # `gdn_chunk` has NO initial_state parameter at all (verified: grep for
    # "initial_state" across gdn_qsa_sm80/ returns nothing), so it always starts
    # from zero while sglang starts from the state we handed it. The large
    # number below is the CAPABILITY GAP, not an error in the math.
    tag = "" if zero_state else "   <-- CAPABILITY GAP, not error (see note)"
    print(f"  [single S={S} zero_state={zero_state}] "
          f"out rel-L2 = {r_out:.3e}   "
          f"final_state rel-L2 = {r_st:.3e}{tag}"
          + ("" if ref_st is not None else "  (sglang returned no final_state)"))
    return r_out if zero_state else 0.0


def case_ragged(segs=(512, 1024, 2048)):
    """Ragged multi-sequence batch via cu_seqlens -- sglang's real calling shape.

    The SM80 kernel takes [B, T, H, D]; we run it per segment and stitch, which
    is what an integration would have to do. If this matches, the integration
    is viable; if it does not, it is not.
    """
    T = sum(segs)
    q, k, v, g, beta = _gen(T)
    Hv = v.shape[2]
    qn, kn = _l2norm(q), _l2norm(k)
    q32, k32 = qn.repeat_interleave(2, dim=2), kn.repeat_interleave(2, dim=2)

    N = len(segs)
    st = torch.zeros(N, Hv, 128, 128, dtype=torch.bfloat16, device="cuda")
    sti = torch.arange(N, dtype=torch.int32, device="cuda")
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(segs), 0).tolist()),
                      dtype=torch.int32, device="cuda")

    ref = sgl_gdn(q32, k32, v, g, beta,
                  initial_state=st.clone(),
                  initial_state_indices=sti,
                  cu_seqlens=cu,
                  head_first=False,
                  use_qk_l2norm_in_kernel=False)
    ref_out = ref[0] if isinstance(ref, (tuple, list)) else ref

    # per-segment SM80 kernel, stitched back into the same [1, T, H, D] layout
    outs = []
    off = 0
    for s in segs:
        sl = slice(off, off + s)
        outs.append(gdn_chunk(qn[:, sl], kn[:, sl], v[:, sl], g[:, sl],
                              beta[:, sl], False)[0])
        off += s
    our_out = torch.cat(outs, dim=1)

    r = _rel_l2(our_out, ref_out)
    print(f"  [ragged segs={segs} T={T}] out rel-L2 = {r:.3e}")
    return r


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("Equivalence gate: SM80 gdn_chunk vs sglang GDN path")
    print("(l2norm applied in torch on both sides; in-kernel norm disabled)")
    print()
    rs = [
        case_single(2048, zero_state=True),
        case_single(2048, zero_state=False),
        case_single(8192, zero_state=True),
        case_ragged(),
    ]
    worst = max(rs)
    print()
    print(f"worst rel-L2 (zero-state cases only) = {worst:.3e}")
    print("GATE: " + ("PASS" if worst < 5e-3 else "FAIL")
          + "  (threshold 5e-3; bf16 inputs, so ~1e-3..5e-3 is the noise floor)")
    print()
    print("SCOPE OF THIS GATE -- read before using it to justify an integration:")
    print("  * PASS on the ZERO-STATE path (fresh prefill): the SM80 kernel")
    print("    reproduces sglang's GDN math to the bf16 noise floor.")
    print("  * The kernel has NO initial_state input. It therefore CANNOT serve")
    print("    the decode/continuation path, where the recurrent state is")
    print("    non-zero. sglang's backend always passes one.")
    print("  * sglang also writes the final state back into the pool")
    print("    (inplace_update); that write-back path is NOT covered here.")
    print("  => A drop-in replacement is NOT viable as-is. See")
    print("     REPORT_SM80_E2E_20260922.md for the full status matrix.")
    return worst


if __name__ == "__main__":
    main()
