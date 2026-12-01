"""Experimental H100 FA4 validation; never patches the user's installed packages."""
import hashlib
import json
from pathlib import Path
import time
import traceback


def patch_fused(root):
    """Enable an experimental 128-wide instantiation, retaining other guards.

    The generic FP8 staging/cast algorithm handles tiled widths. This candidate
    must pass GPU tests before it can be used in a serving benchmark. Relative
    bias uses the existing score modifier, not the unsupported staged-bias path.
    """
    patches = {
        "kernels/ops/attention/flash_attn/cute/interface.py": [
            ("k.shape[-1] not in (256, 512)", "k.shape[-1] not in (128, 256, 512)"),
        ],
        "kernels/ops/attention/flash_attn/cute/flash_fwd_sm90.py": [
            ("self.tile_hdim in (256, 512)", "self.tile_hdim in (128, 256, 512)"),
            ("expected_o = [Float32] if self.is_split_kv else [Float16, BFloat16]",
             "expected_o = [Float32] if self.is_split_kv else [Float16, BFloat16, Float32]"),
        ],
    }
    provenance = {}
    for relative, replacements in patches.items():
        path = root / relative
        before = path.read_text()
        after = before
        for old, new in replacements:
            if after.count(old) != 1:
                raise ValueError(f"Patch anchor changed: {relative}: {old}")
            after = after.replace(old, new)
        path.write_text(after)
        provenance[relative] = {"before_sha256": hashlib.sha256(before.encode()).hexdigest(),
                                "after_sha256": hashlib.sha256(after.encode()).hexdigest()}
    return provenance


def dequantize_pages(cache, scales, page_table, dtype):
    """Explicit reference: each request owns disjoint pages in this test."""
    import torch
    result = torch.zeros(cache.shape, dtype=dtype, device=cache.device)
    for batch, pages in enumerate(page_table):
        for page in pages.tolist():
            result[page] = (cache[page].float() * scales[batch][None, :, None]).to(dtype)
    return result


def probe(output, mode="reference"):
    import sglang
    import torch
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = {"mode": mode, "started_at": time.time(), "cases": [], "status": "running"}
    try:
        result["gpu"] = torch.cuda.get_device_name()
        assert torch.cuda.get_device_capability() == (9, 0), "H100 experiment only"
        if mode == "fused":
            result["patches"] = patch_fused(Path(sglang.__file__).parent)
        from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func
        def fa(q, k, v, **kwargs):
            # Inkling requests FP32 attention outputs before its gate/sink epilogue.
            out = torch.empty(q.shape, device=q.device, dtype=torch.float32)
            return flash_attn_varlen_func(q, k, v, out=out, **kwargs)
        from sglang.srt.models.inkling_common.attn import get_inkling_relative_attention_score_mod
        torch.manual_seed(42)
        # Page-boundary tails, mixed lengths, decode and chunked prefill, full/SWA.
        for qlen, lengths, window, heads in [
            (1, [127, 257], -1, 4), (16, [129, 511], 1023, 4),
            (1, [1025, 1537], 1023, 24), (32, [511, 1025], -1, 24),
        ]:
            case = {"query_length": qlen, "kv_lengths": lengths, "window_left": window,
                    "query_heads": heads, "head_dim": 128}
            result["cases"].append(case)
            try:
                nh = 2 if heads == 4 else 8
                pages_per = (max(lengths) + 127) // 128
                pt = torch.randperm(2 * pages_per, device="cuda", dtype=torch.int32).reshape(2, pages_per)
                q = (torch.randn(2 * qlen, heads, 128, device="cuda") * .4).bfloat16()
                shape = (2 * pages_per, 128, nh, 128)
                k = (torch.randn(shape, device="cuda") * .5).to(torch.float8_e4m3fn)
                v = (torch.randn(shape, device="cuda") * .5).to(torch.float8_e4m3fn)
                ks = torch.linspace(.5, 1.25, 2 * nh, device="cuda").reshape(2, nh)
                vs = torch.linspace(.75, 1.5, 2 * nh, device="cuda").reshape(2, nh)
                kd = dequantize_pages(k, ks, pt, torch.bfloat16)
                vd = dequantize_pages(v, vs, pt, torch.bfloat16)
                rel = (torch.randn(2 * qlen, heads, 1024, device="cuda") * .1).bfloat16()
                kwargs = dict(cu_seqlens_q=torch.tensor([0, qlen, 2 * qlen], dtype=torch.int32, device="cuda"),
                    seqused_k=torch.tensor(lengths, dtype=torch.int32, device="cuda"),
                    max_seqlen_q=qlen, max_seqlen_k=max(lengths), page_table=pt,
                    softmax_scale=128 ** -.5, causal=True, window_size=(window, 0),
                    return_softmax_lse=True, num_splits=1, pack_gqa=False)
                reference, ref_lse = fa(q, kd, vd, rel_bias=rel, **kwargs)
                score_kwargs = dict(score_mod=get_inkling_relative_attention_score_mod(1024), aux_tensors=[rel])
                mapped, mapped_lse = fa(q, kd, vd, **score_kwargs, **kwargs)
                torch.cuda.synchronize()
                case["bias_callback_max_abs"] = (reference.float() - mapped.float()).abs().max().item()
                torch.testing.assert_close(mapped, reference, atol=.005, rtol=.02)
                torch.testing.assert_close(mapped_lse, ref_lse, atol=.005, rtol=.005)
                # Independent dense float32 reference checks page mapping, scales,
                # bottom-right causal alignment, bias and window semantics.
                gold = []
                for b, n in enumerate(lengths):
                    kb = kd[pt[b].long()].reshape(-1, nh, 128)[:n].float().repeat_interleave(heads // nh, 1)
                    vb = vd[pt[b].long()].reshape(-1, nh, 128)[:n].float().repeat_interleave(heads // nh, 1)
                    qb = q[b * qlen:(b + 1) * qlen].float()
                    scores = torch.einsum("qhd,khd->hqk", qb, kb) * 128 ** -.5
                    dist = torch.arange(qlen, device="cuda")[:, None] + n - qlen - torch.arange(n, device="cuda")[None, :]
                    bias = rel[b * qlen:(b + 1) * qlen].float().permute(1, 0, 2)
                    scores += bias.gather(2, dist.clamp(0, 1023)[None].expand(heads, -1, -1)) * ((dist >= 0) & (dist < 1024))[None]
                    mask = dist >= 0
                    if window >= 0:
                        mask &= dist <= window
                    scores.masked_fill_(~mask[None], float("-inf"))
                    gold.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), vb))
                gold = torch.cat(gold)
                case["reference_dense_max_abs"] = (reference.float() - gold).abs().max().item()
                torch.testing.assert_close(reference.float(), gold, atol=.005, rtol=.03)
                if mode == "fused":
                    start = time.perf_counter()
                    fused, fused_lse = fa(q, k, v, k_descale=ks, v_descale=vs, **score_kwargs, **kwargs)
                    torch.cuda.synchronize()
                    case["first_call_s"] = time.perf_counter() - start
                    case["fused_max_abs"] = (fused.float() - reference.float()).abs().max().item()
                    torch.testing.assert_close(fused, reference, atol=.01, rtol=.04)
                    torch.testing.assert_close(fused_lse, ref_lse, atol=.01, rtol=.01)
                case["status"] = "passed"
            except Exception:
                case["status"] = "failed"
                case["traceback"] = traceback.format_exc()
                raise
            finally:
                (output / "probe.json").write_text(json.dumps(result, indent=2))
        result["status"] = "passed"
    except Exception:
        result["status"] = "failed"
        result["traceback"] = traceback.format_exc()
    finally:
        result["finished_at"] = time.time()
        (output / "probe.json").write_text(json.dumps(result, indent=2))
    return result
