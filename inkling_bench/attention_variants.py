"""Guarded source transformations for isolated attention experiments."""


def replace_once(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old,new)


def transform(source, *, stages, lifetime, interior, tma, warp_specialize, v_layout, packed_v, block_n):
    if stages is not None:
        assert stages in [1,2,3,4,5]
        source=replace_once(source,'        num_stages=2,',f'        num_stages={stages},')
    if lifetime:
        assert lifetime in ['late_v','early_scale','both'] and not tma and v_layout=='original'
        if lifetime in ['late_v','both']:
            start=source.index('        if V.dtype.element_ty.primitive_bitwidth == 8:',source.index('        l_i = l_i * alpha'))
            end=source.index('        if V.dtype.element_ty.primitive_bitwidth == 8:',start+20)
            chunk=source[start:end].replace('kv_ptrs','v_ptrs_late')
            pre='''        v_keys_late = n * BLOCK_N + tl.arange(0, BLOCK_N)
        v_page_late = tl.load(block_table + v_keys_late // PAGE, mask=v_keys_late < seqlen_k, other=0)
        v_ptrs_late = v_page_late.to(tl.int64) * stride_kv_blk + (v_keys_late % PAGE) * stride_kv_slot + kv_head * stride_kv_h
'''
            source=source[:start]+pre+chunk+source[end:]
        if lifetime in ['early_scale','both']:
            source=replace_once(source,'        l_i = l_i * alpha + tl.sum(p, 1)',
                '        l_i = l_i * alpha + tl.sum(p, 1)\n        acc = acc * alpha[:, None]')
            source=source.replace('acc = acc * alpha[:, None] + tl.dot','acc = acc + tl.dot')
    if interior:
        start=source.index('        dist = pos[:, None] - keys[None, :]')
        end=source.index('        m_new =',start)
        old=source[start:end]
        fast='''        full_tile = n * BLOCK_N + BLOCK_N <= pos_lo + 1
        if WINDOW > 0:
            full_tile &= n * BLOCK_N >= pos_hi - WINDOW + 1
        if full_tile:
            if not DRAFT:
                if pos_lo - (n * BLOCK_N + BLOCK_N - 1) < E:
                    dist = pos[:, None] - keys[None, :]
                    in_extent = (dist < E) & row_valid[:, None]
                    bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
                    s += bias.to(tl.float32) * LOG2E
        else:
'''
        source=source[:start]+fast+''.join('    '+line+'\n' for line in old.splitlines())+source[end:]
    if tma:
        assert not packed_v and block_n in [32,64,128]
        source=replace_once(source,'    K,\n    V,','    K,\n    V,\n    KD,\n    VD,')
        source=replace_once(source,'        key_cache,\n        value_cache,','        key_cache,\n        value_cache,\n        kd,\n        vd,')
        host=f'''    from triton.tools.tensor_descriptor import TensorDescriptor
    assert key_cache.stride(1) == 2 * head_dim
    kd = TensorDescriptor(key_cache, shape=[key_cache.shape[0]*num_kv_heads*page, head_dim],
        strides=[2*head_dim, 1], block_shape=[{block_n}, head_dim])
'''
        if v_layout=='original':
            host+=f'''    vd = TensorDescriptor(value_cache, shape=[value_cache.shape[0]*num_kv_heads*page, head_dim],
        strides=[2*head_dim, 1], block_shape=[{block_n}, head_dim])
'''
            vload='VD.load([tma_row, 0])'
        else:
            host+=f'''    vd = TensorDescriptor(value_cache, shape=[value_cache.shape[0]*num_kv_heads*head_dim, page],
        strides=[page, 1], block_shape=[head_dim, {block_n}])
'''
            vload='VD.load([(tma_page * (H // G) + kv_head) * D, (n * BLOCK_N) % PAGE]).T'
        source=replace_once(source,'    _rel_attention_kernel[grid](',host+'    _rel_attention_kernel[grid](')
        start=source.index('        if K.dtype.element_ty.primitive_bitwidth == 8:')
        end=source.index('        s = tl.dot(q, k)',start)
        source=source[:start]+'''        tma_page = tl.load(block_table + (n * BLOCK_N) // PAGE)
        tma_row = (tma_page * (H // G) + kv_head) * PAGE + (n * BLOCK_N) % PAGE
        k = KD.load([tma_row, 0]).T
'''+source[end:]
        start=source.index('        if V.dtype.element_ty.primitive_bitwidth == 8:',source.index('        l_i = l_i * alpha'))
        end=source.index('        if V.dtype.element_ty.primitive_bitwidth == 8:',start+20)
        source=source[:start]+f'        v = {vload}\n        v = tl.where(key_valid[:, None], v, 0.0).to(tl.float8e4nv)\n'+source[end:]
    if warp_specialize:
        source=replace_once(source,'    for i in range(num_iters):',
            f'    for i in tl.range(num_iters, num_stages={stages or 2}, warp_specialize=True):')
    return source
