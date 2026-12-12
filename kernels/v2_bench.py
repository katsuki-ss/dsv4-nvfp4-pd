"""Paired full C4 mapper+native attention versus fused C4 on real page data."""
import json
from pathlib import Path
import sys
import torch
from opt_bench import error,fp64_error,timing
from v2_runtime import C4Launcher
from vllm.models.deepseek_v4.common.ops.cache_utils import compute_global_topk_indices_and_lens as map_slots
from vllm.v1.attention.ops.flashmla import flash_mla_with_kvcache,get_mla_metadata

def run(path):
    f=torch.load(path,map_location='cpu',weights_only=True)
    m=f['mapper']; assert f['ratio']==4 and m['block_size']==64
    def cache(name):
        return f[name+'_raw'].cuda().as_strided(f[name+'_shape'],f[name+'_stride'])
    q=f['q'].cuda(); k=cache('k_cache');ek=cache('extra_k_cache')
    ids=f['indices'].cuda();lens=f['topk_length'].cuda();sink=f['attn_sink'].cuda()
    local=m['local'].cuda(); req=m['token_to_req_indices'].cuda(); valid=m['is_valid'].cuda()
    # Remap only physical page IDs; all in-page offsets, original local IDs,
    # request IDs and 1,002,240-byte physical page strides stay unchanged.
    pages=f['extra_k_cache_pages'];source=m['block_table']
    compact=torch.zeros_like(source)
    for i,pg in enumerate(pages):compact[source==pg]=i
    table=compact.cuda()
    b=len(local)
    if b != q.shape[0] or b != f['batch']:
        raise ValueError("C4 mapper, query and fixture batch sizes must match")
    result=torch.empty_like(q); alt=torch.empty_like(q)
    launch=C4Launcher();scale=f['softmax_scale']
    def mapped():
        return map_slots(local,req,table,64,valid)
    def native():
        global_ids,lengths=mapped()
        return flash_mla_with_kvcache(q=q,k_cache=k,block_table=None,cache_seqlens=None,
                 head_dim_v=512,tile_scheduler_metadata=meta,is_fp8_kvcache=True,indices=ids,
                 topk_length=lens,attn_sink=sink,softmax_scale=scale,extra_k_cache=ek,
                 extra_indices_in_kvcache=global_ids[:,None,:],extra_topk_length=lengths,out=result)[0]
    def candidate():
        return launch(q,k,ids,lens,sink,scale,alt,ek,local,req,table,valid)
    gi,ln=mapped()
    assert torch.equal(ln.cpu(),f['extra_topk_length']) and torch.equal(gi[:,None].cpu(),f['extra_indices_in_kvcache'])
    meta=get_mla_metadata()[0]
    ref=native()
    row=dict(file=path.name,batch=b,locations=f['contexts'],compressed_valid=ln.cpu().tolist(),
             gpu_page_stride=ek.stride(0),native_vs_capture=error(ref,f['out'].cuda()),
             candidate_vs_native=error(candidate(),ref))
    row['candidate_vs_fp64']=fp64_error(alt,f)
    row['timing']=timing((native,candidate))
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):candidate()
    def compare():
        nonlocal meta
        meta=get_mla_metadata()[0]; native();graph.replay();return error(alt,result)
    local_orig=local.clone()
    local[:,0]=-1;local[:,2]=-1
    row['interior_holes']=compare()
    # Dynamically change local IDs, physical pages, request mapping, lens and q.
    local.copy_(local_orig);q.neg_();ids[:,0,0]=-1;lens.div_(2,rounding_mode='floor')
    table.copy_(table.flip([1]));req[:b].copy_(req[:b].flip([0]));valid[0]=False
    row['changed_graph_replay']=compare()
    valid[:b]=True; local.fill_(-1)
    row['no_compressed']=compare()
    lens.zero_();row['all_empty']=compare()
    # Exact in-page boundary for logical IDs 63/64/65; table contains
    # in-range compact pages even for a short fixture.
    local[:,:3]=torch.arange(63,66,device=q.device,dtype=local.dtype)[None,:]
    row['cross_page']=compare()
    return row

if __name__=='__main__':
    torch.set_num_threads(2); rows=[]
    for p in sys.argv[1:]:
        row=run(Path(p));rows.append(row)
        print(row['file'],[round(x['p50'],2) for a in ('graph_us','eager_us') for x in row['timing'][a]],
              {k:v['passed'] for k,v in row.items() if isinstance(v,dict) and 'passed' in v},flush=True)
        Path('v2-micro.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
