"""Shared source generator for isolated probes and opt-in serving integration."""


def build_source(source, *, v_layout='original', packed_v=False, block_m=None, block_n=None, warps=None,
                 stages=None, lifetime='', interior=False, tma=False, warp_specialize=False):
    replacements = [
        ('    qk_scale = softmax_scale * LOG2E', '''    if K.dtype.element_ty.primitive_bitwidth == 8:
        q_scale = tl.maximum(tl.max(tl.abs(q.to(tl.float32)), 1), 1.0e-8) / 448.0
        q = (q.to(tl.float32) / q_scale[:, None]).to(tl.float8e4nv)
    qk_scale = softmax_scale * LOG2E'''),
        ('            k = _load_fp8_kv(K, kv_ptrs, key_valid, q.dtype, D).T', '''            k = tl.load(K + kv_ptrs[None, :] + offs_d[:, None],
                        mask=key_valid[None, :], other=0.0)'''),
        ('        s = tl.dot(q, k) * qk_scale', '''        s = tl.dot(q, k) * qk_scale
        if K.dtype.element_ty.primitive_bitwidth == 8:
            s *= q_scale[:, None]'''),
        ('            v = _load_fp8_kv(V, kv_ptrs, key_valid, q.dtype, D)', '''            v = tl.load(V + kv_ptrs[:, None] + offs_d[None, :],
                        mask=key_valid[:, None], other=0.0)'''),
        ('        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)', '''        if V.dtype.element_ty.primitive_bitwidth == 8:
            p8 = (p * 448.0).to(tl.float8e4nv)
            acc = acc * alpha[:, None] + tl.dot(p8, v) / 448.0
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)''')]
    for old,new in replacements:
        assert source.count(old) == 1, old
        source = source.replace(old,new)
    if v_layout == 'transposed':
        # Keep the logical [page, slot, head, dim] tensor, but make slots
        # contiguous in V. FP8 PV can then load its reduction axis packed.
        changes = [
            ('    stride_kv_h,\n', '    stride_kv_h,\n    stride_v_blk,\n    stride_v_slot,\n    stride_v_h,\n    stride_v_d,\n'),
            ('    assert key_cache.stride() == value_cache.stride() and key_cache.stride(3) == 1',
             '    assert key_cache.stride(3) == 1 and value_cache.stride(1) == 1'),
            ('        key_cache.stride(2),\n', '        key_cache.stride(2),\n        *value_cache.stride(),\n'),
            ('            v = tl.load(V + kv_ptrs[:, None] + offs_d[None, :],',
             '            v_ptrs = page.to(tl.int64) * stride_v_blk + (keys % PAGE) * stride_v_slot + kv_head * stride_v_h\n            v = tl.load(V + v_ptrs[:, None] + offs_d[None, :] * stride_v_d,')]
        for old,new in changes:
            assert source.count(old) == 1, old
            source = source.replace(old,new)
    else:
        assert v_layout == 'original'
    if packed_v:
        # Explicitly load four contiguous bytes together. Expand in registers
        # without any float conversion, preserving exact FP8 bit patterns.
        if v_layout == 'original':
            old = '''            v = tl.load(V + kv_ptrs[:, None] + offs_d[None, :],
                        mask=key_valid[:, None], other=0.0)'''
            new = '''            packed_v = tl.load(V.to(tl.pointer_type(tl.uint32))
                + tl.multiple_of(kv_ptrs // 4, D // 4)[:, None] + tl.arange(0, D // 4)[None, :],
                mask=key_valid[:, None], other=0)
            vb = ((packed_v[:, :, None] >> (tl.arange(0, 4)[None, None, :] * 8)) & 255).to(tl.uint8)
            v = vb.reshape(BLOCK_N, D).to(tl.float8e4nv, bitcast=True)'''
        else:
            old = '''            v_ptrs = page.to(tl.int64) * stride_v_blk + (keys % PAGE) * stride_v_slot + kv_head * stride_v_h
            v = tl.load(V + v_ptrs[:, None] + offs_d[None, :] * stride_v_d,
                        mask=key_valid[:, None], other=0.0)'''
            new = '''            keys4 = n * BLOCK_N + tl.arange(0, BLOCK_N // 4) * 4
            pages4 = tl.load(block_table + keys4 // PAGE, mask=keys4 < seqlen_k, other=0)
            ptr4 = pages4.to(tl.int64) * stride_v_blk // 4 + keys4 % PAGE // 4 + kv_head * stride_v_h // 4
            packed_v = tl.load(V.to(tl.pointer_type(tl.uint32))
                + offs_d[:, None] * (stride_v_d // 4) + ptr4[None, :],
                mask=keys4[None, :] < seqlen_k, other=0)
            vb = ((packed_v[:, :, None] >> (tl.arange(0, 4)[None, None, :] * 8)) & 255).to(tl.uint8)
            v = vb.reshape(D, BLOCK_N).trans().to(tl.float8e4nv, bitcast=True)
            v = tl.where(key_valid[:, None], v, 0.0).to(tl.float8e4nv)'''
        assert source.count(old) == 1
        source = source.replace(old, new)
    for value, old, new in [
        (block_m, '    block_m = _block_m(max_query_len, group)', f'    block_m = {block_m}'),
        (block_n, '        BLOCK_N=64 if block_m >= 128 else 128 if block_m <= 32 else 64,', f'        BLOCK_N={block_n},'),
        (warps, '        num_warps=8 if block_m >= 128 else 4,', f'        num_warps={warps},')]:
        if value is not None:
            assert value in [4,8,16,32,64,128,256] and source.count(old) == 1
            source = source.replace(old,new)
    from inkling_bench.attention_variants import transform
    source = transform(source, stages=stages, lifetime=lifetime, interior=interior,
                       tma=tma, warp_specialize=warp_specialize, v_layout=v_layout, packed_v=packed_v, block_n=block_n)
    return source
