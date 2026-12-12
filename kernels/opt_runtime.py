"""SM90 launch plans for vLLM DSV4. The worker owns one instance per process.
Use one reusable eager workspace per device and stream; leave captured buffers
to PyTorch's graph allocator. Launch dimensions stay fixed; every GPU pointer
for changing query, cache and sequence metadata is passed at the call site.
"""
import re
import torch
import triton
from torch._C import _cuda_getCurrentRawStream
from opt_attention import _partial, _merge
try:
    import opt_dispatch
except ModuleNotFoundError as exc:
    if exc.name != "opt_dispatch":
        raise
    from pathlib import Path
    import sys
    raise ImportError(f"Build the Triton dispatch extensions first: {sys.executable} {Path(__file__).with_name('build.py')}") from exc


MAX_DECODE_BATCH = 32


def check_dispatch(module):
    if getattr(module, "MAX_DECODE_BATCH", None) != MAX_DECODE_BATCH:
        from pathlib import Path
        import sys
        raise ImportError(f"Stale {module.__name__} extension. Rebuild both dispatchers: "
                          f"{sys.executable} {Path(__file__).with_name('build.py')}")


check_dispatch(opt_dispatch)


def workspace(q, batch, splits):
    return (torch.empty((batch,splits,32,512),device=q.device,dtype=torch.float32),
            torch.empty((batch,splits,32,2),device=q.device,dtype=torch.float32))


def eager_workspace(scratch, key, q, batch, splits):
    buffers = scratch.get(key)
    if buffers is None or buffers[0].shape[0] < batch:
        # Round up on growth, then reuse the allocation on this device and stream.
        capacity = triton.next_power_of_2(batch)
        buffers = scratch[key] = workspace(q, capacity, splits)
    return buffers


def verify_pointers(kernel, count):
    m=kernel.metadata
    if (m.target.arch != 90 or m.num_warps != 4 or m.num_ctas != 1 or
            m.global_scratch_size or m.profile_scratch_size or m.launch_cooperative_grid or m.launch_pdl):
        raise ValueError(f'Unsupported CUDA kernel metadata: {m}')
    entry=re.search(r'\.entry\s+\w+\s*\((.*?)\)\s*',kernel.asm['ptx'],re.S)
    if entry is None:
        raise ValueError('missing CUDA kernel entry declaration')
    params=entry[1].split(',')
    if not count <= len(params) <= count+2 or not all(re.search(r'\.param\s+\.u64\s+',x) for x in params):
        raise ValueError(f'unexpected runtime CUDA pointer ABI: {params}')
    # No global/profiling scratch is requested; their optional trailing
    # pointer arguments in the installed Triton ABI receive null pointers.
    kernel._init_handles()


class Launcher:
    def __init__(self):
        self.plans={}
        self.scratch={}

    def __call__(self,q,k,ids,lens,sink,scale,out,ek=None,eids=None,elens=None):
        batch=q.shape[0]
        if not 1 <= batch <= MAX_DECODE_BATCH:
            raise ValueError(f"Unsupported Decode batch: {batch}")
        device=q.device.index
        stream=_cuda_getCurrentRawStream(device)
        extra=ek is not None
        if not extra:
            ek,eids,elens=k,ids,lens
        splits=5 if extra else 4
        ptr_key=(device,stream)
        if torch.cuda.is_current_stream_capturing():
            partial,stats=workspace(q,batch,splits)
        else:
            # SWA and C128 share one eager allocation sized for both split counts.
            partial,stats=eager_workspace(self.scratch,ptr_key,q,batch,5)
        pconst=(q.stride(0),ids.stride(0),k.shape[1],k.stride(0),extra,eids.stride(0),
                ek.shape[1],ek.stride(0),splits,scale,32)
        mconst=(splits,triton.next_power_of_2(splits),out.stride(0))
        key=(device,pconst,mconst)
        plan=self.plans.get(key)
        if plan is None:
            pk=_partial.warmup(q,k,ids,lens,ek,eids,elens,partial,stats,*pconst,
                               grid=(batch,2,splits),num_warps=4,num_stages=1)
            mk=_merge.warmup(partial,stats,sink,out,*mconst,grid=(batch,32,4),num_warps=4)
            verify_pointers(pk,9)
            verify_pointers(mk,4)
            handle=opt_dispatch.create_plan(pk.function,mk.function,pk.metadata.shared,mk.metadata.shared,splits)
            plan=self.plans[key]=(handle,pk,mk)
        opt_dispatch.launch(plan[0],batch,stream,q,k,ids,lens,ek,eids,elens,partial,stats,sink,out)
        return out
