"""Experimental H100 opt-in for vLLM's existing Inkling FP8 Triton kernels."""
import hashlib
from pathlib import Path


def install():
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
    return {str(path.relative_to(Path(vllm.__file__).parent)): {
        "before_sha256": hashlib.sha256(before.encode()).hexdigest(),
        "after_sha256": hashlib.sha256(after.encode()).hexdigest(),
        "kv_scales": "unit scales; no calibrated KV scales supported by this prototype"}}
