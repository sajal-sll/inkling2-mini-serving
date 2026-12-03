"""Experimental H100 opt-in for vLLM's existing Inkling FP8 Triton kernels."""
import hashlib
from pathlib import Path


def install(native_attention=False):
    import vllm
    path = Path(vllm.__file__).parent / "models/inkling2/nvidia/attention.py"
    before = path.read_text()
    anchor = '        supported: tuple[str, ...] = ("auto", "bfloat16")'
    if before.count(anchor) != 1:
        raise ValueError("Pinned vLLM Inkling dtype guard changed")
    after = before.replace(anchor, anchor + '''
        # Experimental SM90 cache-only extension. Existing FP8 read/decode
        # kernels are GPU-tested separately; full-model validation is required.
        if current_platform.is_device_capability_family(90):
            supported += ("fp8", "fp8_e4m3")''')
    path.write_text(after)
    changes = {str(path.relative_to(Path(vllm.__file__).parent)): {
        "before_sha256": hashlib.sha256(before.encode()).hexdigest(),
        "after_sha256": hashlib.sha256(after.encode()).hexdigest(),
        "kv_scales": "unit scales; no calibrated KV scales supported by this prototype"}}
    if native_attention:
        from inkling_bench.native_attention_source import build_source
        kernel=path.parent/'ops/attention_sm90.py'
        baseline=kernel.read_text()
        native=build_source(baseline,packed_v=True,block_m=64,block_n=64,warps=4,
                            stages=2,lifetime='both',interior=True)
        native=native.replace('_rel_attention_kernel','_rel_attention_native_fp8_kernel')
        destination=kernel.with_name('attention_sm90_native_fp8.py')
        destination.write_text(native)
        dispatch='''

# Experimental native FP8 only for sufficiently large prefill queries.
# Decode, gated/split paths, BF16 caches, and unsupported shapes retain the
# pinned implementation. Import before runtime capture/compilation begins.
from .attention_sm90_native_fp8 import rel_attention as _native_fp8_rel_attention
_bf16_math_rel_attention = rel_attention

def rel_attention(q, key_cache, value_cache, out, lse, rel_logits, gate=None, sinks=None, **kwargs):
    use_native = (
        key_cache.dtype == torch.float8_e4m3fn
        and value_cache.dtype == torch.float8_e4m3fn
        and kwargs.get('mode') == MODE_OUT_LSE
        and kwargs.get('num_splits') == 1
        and kwargs.get('max_query_len', 0) >= 128
        and rel_logits is not None
        and q.shape[-1] == 128
        and q.shape[1] == 3 * key_cache.shape[2]
        and key_cache.stride() == value_cache.stride()
        and key_cache.stride(3) == 1
    )
    impl = _native_fp8_rel_attention if use_native else _bf16_math_rel_attention
    return impl(q, key_cache, value_cache, out, lse, rel_logits, gate, sinks, **kwargs)
'''
        kernel.write_text(baseline+dispatch)
        changes[str(kernel.relative_to(Path(vllm.__file__).parent))]={
            'before_sha256':hashlib.sha256(baseline.encode()).hexdigest(),
            'after_sha256':hashlib.sha256((baseline+dispatch).encode()).hexdigest(),
            'dispatch':'FP8 cache, D128, GQA3, unsplit MODE_OUT_LSE prefill with max_query_len>=128; other paths unchanged'}
        changes[str(destination.relative_to(Path(vllm.__file__).parent))]={
            'after_sha256':hashlib.sha256(native.encode()).hexdigest(),
            'configuration':'packed V, M64/N64, 4 warps, 2 stages, interior tiles, late V pointers and early accumulator rescaling'}
    return changes
