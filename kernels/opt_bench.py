"""Paired real-fixture GPU-event graph replay + eager wall microbenchmark."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import time
from opt_reference import reference as cpu_reference, errors as cpu_errors
import torch
from opt_runtime import Launcher
split_decode = Launcher()
from vllm.v1.attention.ops.flashmla import flash_mla_with_kvcache, get_mla_metadata
ROOT = Path(__file__).resolve().parent


def synthetic():
    # Compiler smoke only. This is never used as real evidence.
    b = 1
    q = torch.randn(b,1,64,512,device='cuda',dtype=torch.bfloat16)
    def cache(pg):
        return torch.zeros((6,pg,1,584),dtype=torch.uint8,device='cuda')
    def indices(pg):
        return (torch.arange(128,device='cuda',dtype=torch.int32)%(6*pg)).reshape(1,1,128)
    def ln(n): return torch.full((b,),n,dtype=torch.int32,device='cuda')
    for extra in (False, True):
        args = [q,cache(256),indices(256),ln(128),torch.zeros(64,device='cuda'),
                512**-.5,torch.empty_like(q)]
        if extra: args.extend([cache(2),indices(2),ln(8)])
        y=split_decode(*args)
        assert (y[:,:,:32,:] == 0).all().item()
    print('compiled both ratios on SM90; synthetic zero-output smoke only',flush=True)


def error(output, reference):
    a=output[:,:,:32,:].float()
    r=reference[:,:,:32,:].float()
    if not (torch.isfinite(a).all() and torch.isfinite(r).all()):
        return {'passed':False,'nonfinite':True}
    diff=(a-r).abs()
    norm=torch.linalg.vector_norm(r)
    rel=(torch.linalg.vector_norm(a-r)/norm.clamp_min(1e-20)).item()
    cosine=(torch.nn.functional.cosine_similarity(a.flatten(),r.flatten(),dim=0).item()
            if norm.item() else float(not a.any().item()))
    over=(diff > (.02 + .025*r.abs())).sum().item()
    return dict(passed=rel<=.01 and cosine>=.9999 and over==0,
                rel_l2=rel,cosine=cosine,max_abs=diff.max().item(),outside_tolerance=over)


def fp64_error(output, data):
    observed = output[:, :, :32].cpu()
    expected = cpu_reference(data)
    # Apply the same acceptance gate as FlashMLA and keep full FP64 diagnostics.
    return {**error(observed, expected), **cpu_errors(observed, expected)}


def quantile(arr,p):
    vals=sorted(arr)
    return vals[math.ceil(p*len(vals))-1]


def timing(funcs):
    for _ in range(12):
        for f in funcs: f()
    torch.cuda.synchronize()
    graph=[]
    for f in funcs:
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(8): f()
        graph.append(g)
    samples=[[],[]]; wall=[[],[]]
    for i in range(31):
        order=[0,1] if i%2==0 else [1,0]
        for idx in order:
            start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(10): graph[idx].replay()
            end.record();end.synchronize()
            samples[idx].append(start.elapsed_time(end)*1000/80)
        for idx in reversed(order):
            t=time.perf_counter()
            for _ in range(24):funcs[idx]()
            torch.cuda.synchronize()
            wall[idx].append((time.perf_counter()-t)*1e6/24)
    return dict(graph_us=[dict(p50=median(x),p95=quantile(x,.95),raw=x) for x in samples],
                eager_us=[dict(p50=median(x),p95=quantile(x,.95),raw=x) for x in wall])


def fixture(path, add_edge):
    data=torch.load(path,weights_only=True,map_location='cpu')
    def gpu(key):
        x=data[key];return x.cuda() if x is not None else None
    def cache(key):
        raw=gpu(key+'_raw')
        return None if raw is None else raw.as_strided(data[key+'_shape'],data[key+'_stride'])
    q,k,ids,lens=gpu('q'),cache('k_cache'),gpu('indices'),gpu('topk_length')
    sink,ek,eids,elens=gpu('attn_sink'),cache('extra_k_cache'),gpu('extra_indices_in_kvcache'),gpu('extra_topk_length')
    opts=dict(q=q,k_cache=k,block_table=None,cache_seqlens=None,head_dim_v=512,
              is_fp8_kvcache=True, indices=ids,topk_length=lens,attn_sink=sink,
              softmax_scale=data['softmax_scale'],extra_k_cache=ek,extra_indices_in_kvcache=eids,
              extra_topk_length=elens)
    nativeout=torch.empty_like(q)
    altout=torch.empty_like(q)
    def native(): return flash_mla_with_kvcache(**opts,tile_scheduler_metadata=meta,out=nativeout)[0]
    def candidate(): return split_decode(q,k,ids,lens,sink,data['softmax_scale'],altout,ek,eids,elens)
    meta=get_mla_metadata()[0]
    reference=native()
    replay_error=error(reference,gpu('out'))
    contract_error=error(candidate(),reference)
    row={'file':path.name, 'ratio':data['ratio'],'batch':q.shape[0],
         'native_vs_capture':replay_error,'candidate_vs_native':contract_error}
    row['candidate_vs_fp64']=fp64_error(altout,data)
    row['timing']=timing((native,candidate))
    # A single captured graph must follow new token contents, selected slots and
    # per-request lengths, rather than reusing capture-time query/indices values.
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): candidate()
    q_original=q.clone(); lens_original=lens.clone(); ids_original=ids.clone()
    elens_original=None if elens is None else elens.clone()
    q.neg_(); lens.div_(2,rounding_mode='floor'); ids[...,0]=-1
    if elens is not None: elens.div_(2,rounding_mode='floor')
    meta=get_mla_metadata()[0]
    reference=native()
    g.replay()
    row['changed_graph_replay']=error(altout,reference)
    q.copy_(q_original); lens.copy_(lens_original); ids.copy_(ids_original)
    if elens is not None: elens.copy_(elens_original)
    if add_edge:
        row['masked']={}
        opts['indices']=ids=ids.clone()
        if eids is not None:
            opts['extra_indices_in_kvcache']=eids=eids.clone()
        ids[...,0]=-1
        if eids is not None: eids[...,0]=-1
        meta=get_mla_metadata()[0]
        row['masked']['sentinel_inside_active']=error(candidate(),native())
        opts['topk_length']=lens=torch.zeros_like(lens)
        if elens is not None:opts['extra_topk_length']=elens=torch.zeros_like(elens)
        meta=get_mla_metadata()[0]
        row['masked']['empty']=error(candidate(),native())
    return row


if __name__ == '__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--output',default='kernel-micro.json')
    cli.add_argument('fixtures',nargs='*')
    cfg=cli.parse_args()
    torch.set_num_threads(2)
    if cfg.smoke:
        synthetic()
    else:
        assert cfg.fixtures
        rows=[]
        for p in cfg.fixtures:
            row=fixture(Path(p),True)
            rows.append(row)
            print(row['file'], row['native_vs_capture'],row['candidate_vs_native'],row['masked'],
                  [round(i['p50'],2) for i in row['timing']['graph_us']],flush=True)
            (ROOT/cfg.output).write_text(json.dumps(rows,indent=2,allow_nan=False))
