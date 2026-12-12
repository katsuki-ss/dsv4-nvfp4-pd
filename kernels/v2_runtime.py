"""C4-only split-KV with access to layer-local top-k and the current request table."""
import torch
from torch._C import _cuda_getCurrentRawStream
from opt_runtime import MAX_DECODE_BATCH,check_dispatch,eager_workspace,verify_pointers,workspace
from v2_attention import _c4,_merge_active
try:
    import v2_dispatch
except ModuleNotFoundError as exc:
    if exc.name != "v2_dispatch":
        raise
    from pathlib import Path
    import sys
    raise ImportError(f"Build the Triton dispatch extensions first: {sys.executable} {Path(__file__).with_name('build.py')}") from exc

check_dispatch(v2_dispatch)


class C4Launcher:
    def __init__(self):
        self.scratch={}
        self.plans={}

    def __call__(self,q,k,ids,lens,sink,scale,out,ek,local,req,table,valid):
        batch=q.shape[0]
        if not 1 <= batch <= MAX_DECODE_BATCH:
            raise ValueError(f"Unsupported Decode batch: {batch}")
        device=q.device.index
        stream=_cuda_getCurrentRawStream(device)
        if torch.cuda.is_current_stream_capturing():
            partial,stats=workspace(q,batch,20)
        else:
            ptr=(device,stream)
            partial,stats=eager_workspace(self.scratch,ptr,q,batch,20)
        pc=(q.stride(0),ids.stride(0),k.shape[1],k.stride(0),
            local.stride(0),table.stride(0),ek.stride(0),scale,32)
        mc=(20,32,out.stride(0))
        key=(device,pc,mc)
        plan=self.plans.get(key)
        if plan is None:
            pk=_c4.warmup(q,k,ids,lens,ek,local,req,table,valid,partial,stats,*pc,
                          grid=(batch,2,20),num_warps=4,num_stages=1)
            mk=_merge_active.warmup(partial,stats,sink,out,*mc,grid=(batch,32,4),num_warps=4)
            verify_pointers(pk,11)
            verify_pointers(mk,4)
            handle=v2_dispatch.create_plan(pk.function,mk.function,pk.metadata.shared,mk.metadata.shared,20)
            plan=self.plans[key]=(handle,pk,mk)
        v2_dispatch.launch(plan[0],batch,stream,q,k,ids,lens,ek,local,req,table,valid,partial,stats,sink,out)
        return out
