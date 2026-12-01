"""Isolated native FP8 QK/PV experiment; never patches the serving module."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback


def probe(output, sustained=False, large=False, counter_mode=None, v_layout='original', packed_v=False, block_m=None, block_n=None, warps=None,
          stages=None, lifetime='', interior=False, tma=False, warp_specialize=False,
          shapes_override=None, batch_size=2, decode=False, splits=1, seed=42):
    import torch
    from vllm.models.inkling2.nvidia.ops import attention_sm90 as original
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = dict(status='running', mode='native_fp8_attention', v_layout=v_layout, cases=[], started_at=time.time())
    result['tuning'] = dict(packed_v=packed_v, block_m=block_m, block_n=block_n, warps=warps,
        stages=stages,lifetime=lifetime,interior=interior,tma=tma,warp_specialize=warp_specialize,decode=decode,splits=splits,seed=seed)
    try:
        assert torch.cuda.get_device_capability() == (9, 0)
        result['gpu'] = torch.cuda.get_device_name()
        source = Path(original.__file__).read_text()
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
        path = output / 'native_fp8_attention_kernel.py'
        path.write_text(source)
        result['source_sha256'] = hashlib.sha256(source.encode()).hexdigest()
        spec = importlib.util.spec_from_file_location('native_fp8_attention_kernel', path)
        candidate = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = candidate
        spec.loader.exec_module(candidate)
        torch.manual_seed(seed)
        shapes = [(8192,8192,0),(32768,32768,0)] if large else [(1,2048,0),(128,2048,0),(128,32768,0),(128,32768,1024)]
        if shapes_override:
            shapes = shapes_override
        if counter_mode:
            shapes = shapes_override[:1] if shapes_override else [(32768,32768,0)]
        graph_repeats = 1 if large or any(s[0]>=8192 for s in shapes) else 20
        for qlen,length,window in shapes:
            batch,heads,nh,d,page = batch_size,24,8,128,128
            pages = (length+page-1)//page
            pt = torch.randperm(batch*pages,device='cuda',dtype=torch.int32).reshape(batch,pages)
            packed = (torch.randn(batch*pages,nh,page,2*d,device='cuda')*.5).to(torch.float8_e4m3fn)
            k,v = packed.transpose(1,2).split(d,dim=-1)
            candidate_v = v
            if v_layout == 'transposed':
                candidate_v = v.permute(0,2,3,1).contiguous().permute(0,3,1,2)
                assert torch.equal(candidate_v.float(), v.float())
            q = (torch.randn(batch*qlen,heads,d,device='cuda')*.4).bfloat16()
            rel = (torch.randn(batch*qlen+128,heads,1280,device='cuda')*.1).bfloat16()
            kw = dict(block_table=pt,cache_seqlens=torch.full((batch,),length,device='cuda',dtype=torch.int32),
                cu_seqlens_q=torch.arange(batch+1,device='cuda',dtype=torch.int32)*qlen,
                max_query_len=qlen,softmax_scale=d**-.5,window=window,num_splits=1,mode=original.MODE_OUT_LSE)
            outs = [torch.empty(q.shape,device='cuda',dtype=torch.float32) for _ in range(2)]
            lses = [torch.empty(heads,batch*qlen,device='cuda',dtype=torch.float32) for _ in range(2)]
            funcs = [lambda: original.rel_attention(q,k,v,outs[0],lses[0],rel,**kw),
                     lambda: candidate.rel_attention(q,k,candidate_v,outs[1],lses[1],rel,**kw)]
            if decode:
                from vllm.models.inkling2.nvidia.ops.attention import _rel_decode_combine_kernel
                from vllm.triton_utils import triton
                gate=torch.randn(batch*qlen,heads*d,device='cuda',dtype=torch.bfloat16)*.2
                sink=torch.randn(batch*qlen,heads,device='cuda',dtype=torch.bfloat16)*.2
                parts=torch.empty((splits,*q.shape),device='cuda',dtype=torch.float32)
                part_lse=torch.empty((splits,batch*qlen,heads),device='cuda',dtype=torch.float32)
                def ref_decode():
                    original.rel_attention(q,k,v,outs[0],None,rel,gate,sink,**dict(kw,mode=original.MODE_GATED))
                def new_decode():
                    candidate.rel_attention(q,k,candidate_v,outs[1] if splits==1 else parts,None if splits==1 else part_lse,rel,gate,sink,
                        **dict(kw,mode=original.MODE_GATED if splits==1 else original.MODE_PARTIAL,num_splits=splits))
                    if splits>1:
                        nt=batch*qlen
                        bd=d if nt*heads>=512 else 32
                        nw=(2 if splits>32 else 1) if bd==d else 4
                        _rel_decode_combine_kernel[(nt,heads,d//bd)](parts,part_lse,gate,sink,outs[1],nt,nt,gate.stride(0),sink.stride(0),
                            H=heads,D=d,NUM_SPLITS=splits,BLOCK_S=triton.next_power_of_2(splits),BLOCK_D=bd,GATED=True,launch_pdl=False,num_warps=nw)
                funcs=[ref_decode,new_decode]
            case = dict(query_length=qlen,kv_length=length,window=window,batch=batch,decode=decode,splits=splits)
            result['cases'].append(case)
            if counter_mode:
                fn=funcs[0 if counter_mode=='bf16' else 1]
                deadline=time.monotonic()+10
                while time.monotonic()<deadline:
                    fn(); torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                fn(); torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                result['status']='counter_target_completed'
                result['counter_mode']=counter_mode
                result['finished_at']=time.time()
                (output/'probe.json').write_text(json.dumps(result,indent=2))
                return result
            for fn in funcs: fn()
            torch.cuda.synchronize()
            diff = outs[1]-outs[0]
            case.update(max_abs=diff.abs().max().item(),
                relative_rmse=(diff.square().mean()/outs[0].square().mean()).sqrt().item(),
                lse_max_abs=None if decode else (lses[1]-lses[0]).abs().max().item(),
                finite=bool(torch.isfinite(outs[1]).all()))
            # Fixed CUDA graph repeats exclude host dispatch, identical for both paths.
            times=[]
            graphs=[]
            for fn in funcs:
                for _ in range(5): fn()
                torch.cuda.synchronize()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(graph_repeats): fn()
                graphs.append(graph)
                for _ in range(3): graph.replay()
                torch.cuda.synchronize()
                durations=[]
                for _ in range(5):
                    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    start.record(); graph.replay(); end.record(); end.synchronize()
                    durations.append(start.elapsed_time(end)/graph_repeats)
                times.append(sorted(durations)[2])
            case.update(cache_only_bf16_math_ms=times[0],native_fp8_math_ms=times[1],speedup=times[0]/times[1])
            if sustained:
                from inkling_bench.kernel_steady import measure
                pairs = sum(min(length-qlen+t+1, window or length) for t in range(qlen))
                fp8_verified=any('mma' in line and ('e4m3' in line or 'e5m2' in line)
                    for cache in candidate._rel_attention_kernel.device_caches.values()
                    for compiled in cache[0].values() if hasattr(compiled,'asm')
                    for line in compiled.asm.get('ptx','').splitlines())
                case['sustained'] = measure(graphs, 4*batch*heads*d*pairs, graph_repeats=graph_repeats,peaks=(989,1979 if fp8_verified else 989))
            # Collect compiled PTX to verify FP8 instructions, rather than infer from dtypes.
        ptxs=[]
        resources=[]
        irs=[]
        for cache in candidate._rel_attention_kernel.device_caches.values():
            for compiled in cache[0].values():
                if hasattr(compiled,'asm') and 'ptx' in compiled.asm:
                    ptxs.append(compiled.asm['ptx'])
                    resources.append(dict(registers=getattr(compiled,'n_regs',None),spills=getattr(compiled,'n_spills',None),metadata=str(compiled.metadata)))
                    irs.append(compiled.asm.get('ttgir',''))
        (output/'native_fp8_attention.ptx').write_text('\n'.join(ptxs))
        (output/'native_fp8_attention.ttgir').write_text('\n'.join(irs))
        result['compiled_resources']=resources
        result['warp_specialization_ir']=[line.strip() for ir in irs for line in ir.splitlines() if 'warp_specialize' in line]
        lines=[line.strip() for ptx in ptxs for line in ptx.splitlines()
               if ('mma' in line and ('e4m3' in line or 'e5m2' in line))]
        result['fp8_mma_instructions']=sorted(set(lines))
        result['fp8_mma_verified']=bool(lines)
        result['matrix_instruction_types']=sorted(set(line.strip().split()[0] for ptx in ptxs for line in ptx.splitlines() if 'mma.sync' in line or 'wgmma.mma_async' in line))
        result['tma_instructions']=sorted(set(line.strip() for ptx in ptxs for line in ptx.splitlines() if 'cp.async.bulk.tensor' in line))
        result['status']='measured' if lines or (decode and result['matrix_instruction_types']) else 'instruction_verification_missing'
        if decode and not lines:
            result['arithmetic_note']='Compiler lowered quantized operands to non-FP8 matrix instructions; do not label these timings native FP8 arithmetic.'
        result['limitations']='Synthetic inputs; unit KV scales; no model quality, gated/split decode, or serving integration validation. Timing compares identical quantized KV with BF16 versus FP8 math.'
    except Exception:
        result['status']='failed'
        result['traceback']=traceback.format_exc()
    result['finished_at']=time.time()
    (output/'probe.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('output')
    parser.add_argument('--counter-mode',choices=['bf16','fp8'])
    parser.add_argument('--config-file')
    parser.add_argument('--v-layout',choices=['original','transposed'],default='original')
    parser.add_argument('--packed-v',action='store_true')
    parser.add_argument('--block-m',type=int)
    parser.add_argument('--block-n',type=int)
    parser.add_argument('--warps',type=int)
    args=parser.parse_args()
    config=json.loads(Path(args.config_file).read_text()) if args.config_file else dict(v_layout=args.v_layout,packed_v=args.packed_v,block_m=args.block_m,block_n=args.block_n,warps=args.warps)
    result=probe(args.output,counter_mode=args.counter_mode,**config)
    print(json.dumps({k:result.get(k) for k in ['status','traceback']}))
    if result['status']=='failed':
        raise SystemExit(1)
