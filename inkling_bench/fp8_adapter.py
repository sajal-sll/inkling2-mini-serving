"""Opt-in experimental FA4 adapter, applied only inside disposable GPU workers."""
import hashlib
from pathlib import Path


def install(mode):
    import sglang
    from inkling_bench.fp8_probe import patch_fused
    if mode not in ("reference", "fused", "bf16_control"):
        raise ValueError("Unknown experimental FP8 mode")
    root = Path(sglang.__file__).parent
    changes = patch_fused(root) if mode == "fused" else {}

    def edit(relative, old, new):
        path = root / relative
        before = path.read_text()
        if before.count(old) != 1:
            raise ValueError(f"Experimental patch anchor changed: {relative}: {old}")
        after = before.replace(old, new)
        path.write_text(after)
        changes[relative] = {"before_sha256": hashlib.sha256(before.encode()).hexdigest(),
                             "after_sha256": hashlib.sha256(after.encode()).hexdigest()}

    edit("srt/layers/attention/flashattention_backend.py",
         "model_head_dim not in (256, 512)", "model_head_dim not in (128, 256, 512)")
    # Use the normal projection + gate/sink path. The compact decode epilogue
    # bypasses the wrapper and has not been validated for this experiment.
    edit("srt/models/inkling_common/inkling2_attn.py",
         "not mxfp8\n            and self.fused_decode_prologue",
         "False  # experimental FP8: use standard projection and gate/sink\n            and self.fused_decode_prologue")
    anchor = "    q, k, v, qv = [_maybe_contiguous(t) for t in (q, k, v, qv)]"
    injected = f'''    # Explicitly opt-in experimental FP8 storage path; not a stock backend.
    if (k.dtype == torch.float8_e4m3fn or {mode == "bf16_control"!r}) and q.shape[-1] == 128:
        from inkling_bench.fp8_adapter import adapt
        k, v, k_descale, v_descale, score_mod, aux_tensors, rel_bias = adapt(
            {mode!r}, q, k, v, k_descale, v_descale, rel_bias,
            rel_bias_presheared, score_mod, aux_tensors)
        pack_gqa = False
        num_splits = 1
''' + anchor
    edit("kernels/ops/attention/flash_attention_v4.py", anchor, injected)
    return changes


def adapt(mode, q, k, v, ks, vs, bias, presheared, score_mod, aux):
    import torch
    if presheared:
        raise ValueError("Experimental FP8 requires unsheared relative bias")
    if mode == "reference":
        # Serving uses a scalar scale per layer, expanded to request/head axes.
        # Reference-only: graph capture disabled, so verify this precondition.
        def expand(t, scale):
            if scale is None:
                return t.to(q.dtype)
            if not torch.all(scale == scale.flatten()[0]).item():
                raise ValueError("Reference serving adapter requires scalar KV scales")
            return (t.float() * scale.flatten()[0]).to(q.dtype)
        return expand(k, ks), expand(v, vs), None, None, score_mod, aux, bias
    if bias is not None:
        if score_mod is not None or aux is not None:
            raise ValueError("Refuse to overwrite existing attention score modifier")
        from sglang.srt.models.inkling_common.attn import get_inkling_relative_attention_score_mod
        score_mod = get_inkling_relative_attention_score_mod(bias.shape[-1])
        aux = [bias]
    return k, v, ks, vs, score_mod, aux, None
