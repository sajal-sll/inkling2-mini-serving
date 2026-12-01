"""Validate existing vLLM Hopper FP8 loaders without enabling model serving."""
import json
from pathlib import Path
import time
import traceback


def probe(output):
    import torch
    from vllm.models.inkling2.nvidia.ops.attention_sm90 import rel_attention, MODE_OUT_LSE
    from vllm.models.inkling2.nvidia.ops.attention import rel_decode_attention
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = dict(mode="vllm_fp8_loader", started_at=time.time(), cases=[], status="running")
    try:
        assert torch.cuda.get_device_capability() == (9, 0)
        result["gpu"] = torch.cuda.get_device_name()
        torch.manual_seed(42)
        for qlen, lengths, window in [(1, [127, 257], 0), (16, [129, 511], 1024), (32, [1025, 1537], 0)]:
            case = dict(query_length=qlen, kv_lengths=lengths, window=window)
            result["cases"].append(case)
            heads, nh, d = 24, 8, 128
            pages_per = (max(lengths) + 127) // 128
            pt = torch.randperm(2 * pages_per, dtype=torch.int32, device="cuda").reshape(2, pages_per)
            # Preserve the actual interleaved K/V allocation and non-contiguous strides.
            packed = (torch.randn(2 * pages_per, nh, 128, 2*d, device="cuda") * .5).to(torch.float8_e4m3fn)
            k, v = packed.transpose(1, 2).split(d, dim=-1)
            packed_ref = packed.bfloat16()
            kr, vr = packed_ref.transpose(1, 2).split(d, dim=-1)
            q = (torch.randn(2 * qlen, heads, d, device="cuda") * .4).bfloat16()
            rel = (torch.randn(2 * qlen + 128, heads, 1280, device="cuda") * .1).bfloat16()
            gate = torch.randn(2 * qlen, heads*d, device="cuda").bfloat16()
            sinks = torch.randn(2 * qlen, heads, device="cuda").bfloat16()
            common = dict(block_table=pt, cache_seqlens=torch.tensor(lengths, dtype=torch.int32, device="cuda"),
                          cu_seqlens_q=torch.tensor([0,qlen,2*qlen], dtype=torch.int32, device="cuda"),
                          max_query_len=qlen, softmax_scale=d**-.5)
            outs, lses = [], []
            for key, value in [(kr,vr),(k,v)]:
                out = torch.empty(q.shape, dtype=torch.float32, device="cuda")
                lse = torch.empty(heads, 2*qlen, dtype=torch.float32, device="cuda")
                rel_attention(q,key,value,out,lse,rel,window=window,num_splits=1,mode=MODE_OUT_LSE,**common)
                outs.append(out);lses.append(lse)
            torch.cuda.synchronize()
            case["fp8_reference_max_abs"] = (outs[0]-outs[1]).abs().max().item()
            torch.testing.assert_close(outs[1],outs[0],atol=.005,rtol=.02)
            torch.testing.assert_close(lses[1],lses[0],atol=.005,rtol=.005)
            gold=[]
            gold_lses=[]
            for b,n in enumerate(lengths):
                kb=kr[pt[b].long()].reshape(-1,nh,d)[:n].float().repeat_interleave(3,1)
                vb=vr[pt[b].long()].reshape(-1,nh,d)[:n].float().repeat_interleave(3,1)
                qb=q[b*qlen:(b+1)*qlen].float()
                scores=torch.einsum('qhd,khd->hqk',qb,kb)*d**-.5
                keys=torch.arange(n,device='cuda')
                tok=torch.arange(qlen,device='cuda')
                dist=tok[:,None]+n-qlen-keys[None,:]
                tile_end=torch.minimum((tok//128+1)*128,torch.tensor(qlen,device='cuda'))
                base=((n-qlen+tile_end+127)//128)*128-1280
                idx=keys[None,:]-base[:,None]
                rb=rel[b*qlen:(b+1)*qlen].float().permute(1,0,2)
                scores+=rb.gather(2,idx.clamp(0,1279)[None].expand(heads,-1,-1))*((dist>=0)&(dist<1024))[None]
                mask=dist>=0
                if window:mask &= dist<window
                scores.masked_fill_(~mask[None],float('-inf'))
                gold.append(torch.einsum('hqk,khd->qhd',scores.softmax(-1),vb))
                gold_lses.append(scores.logsumexp(-1))
            gold=torch.cat(gold)
            gold_lse=torch.cat(gold_lses,dim=1)
            case['dense_reference_max_abs']=(outs[1]-gold).abs().max().item()
            torch.testing.assert_close(outs[1],gold,atol=.005,rtol=.03)
            torch.testing.assert_close(lses[1],gold_lse,atol=.005,rtol=.005)
            gated_gold=(gold*gate.float().reshape_as(gold).sigmoid()*
                        (gold_lse.T-sinks.float()).sigmoid().unsqueeze(-1)).reshape(2*qlen,-1)
            # The model routes larger query chunks to prefill, not the bounded
            # decode/verify entrypoint (its 64-row tile includes the GQA group).
            for splits in ([1,2,4] if qlen <= 16 else []):
                values=[]
                for key,value in [(kr,vr),(k,v)]:
                    out=torch.empty(2*qlen,heads*d,device='cuda',dtype=torch.bfloat16)
                    rel_decode_attention(q,key,value,rel,gate,sinks,out,
                        num_actual_tokens=2*qlen,is_local=bool(window),num_splits=splits,**common)
                    values.append(out)
                torch.cuda.synchronize()
                case[f'gated_split{splits}_max_abs']=(values[0].float()-values[1].float()).abs().max().item()
                torch.testing.assert_close(values[1],values[0],atol=.005,rtol=.02)
                torch.testing.assert_close(values[1].float(),gated_gold,atol=.005,rtol=.03)
            case['status']='passed'
        result['status']='passed'
    except Exception:
        result['status']='failed'
        result['traceback']=traceback.format_exc()
    result['finished_at']=time.time()
    (output/'probe.json').write_text(json.dumps(result,indent=2))
    return result
