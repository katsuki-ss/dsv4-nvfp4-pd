"""Run-scoped composite worker for verified eager or full-decode graph operation."""
import functools
import json
import os
from pathlib import Path
import torch
from opt_worker import OptWorker
from opt_attention import supported_cache,supported_indices,supported_lengths
from v2_runtime import C4Launcher, MAX_DECODE_BATCH


class FusedWorker(OptWorker):
    def init_device(self):
        result=super().init_device()
        if torch.cuda.get_device_capability()!=(9,0) or self.vllm_config.model_config.max_model_len>4096:
            return result
        from vllm.models.deepseek_v4.nvidia.flashmla import DeepseekV4FlashMLAAttention
        cls=DeepseekV4FlashMLAAttention
        previous=cls._forward_decode
        launch=C4Launcher()
        hits=set()
        logdir=Path(os.environ['V2_KERNEL_HITS'])

        @functools.wraps(previous)
        def decode(layer,q,kv_cache,swa_metadata,attn_metadata,swa_only,output):
            if layer.compress_ratio!=4 or swa_only or attn_metadata is None:
                return previous(layer,q,kv_cache,swa_metadata,attn_metadata,swa_only,output)
            n=q.shape[0]
            cache=layer.swa_cache_layer.kv_cache
            ids=swa_metadata.decode_swa_indices
            lengths=swa_metadata.decode_swa_lens
            local=layer.topk_indices_buffer
            req=swa_metadata.token_to_req_indices
            table=attn_metadata.block_table
            valid=swa_metadata.is_valid_token
            if (1<=n<=MAX_DECODE_BATCH and n==swa_metadata.num_decodes and layer.n_local_heads==32
                    and layer.padded_heads==64 and q.shape[1:]==(64,512) and output.shape==q.shape
                    and q.dtype==output.dtype==torch.bfloat16 and q.stride()[1:]==(512,1)
                    and output.stride()[1:]==(512,1) and layer.attn_sink.dtype==torch.float32
                    and layer.attn_sink.is_contiguous() and supported_cache(cache)
                    and supported_cache(kv_cache) and attn_metadata.block_size==256 and kv_cache.shape[1]==64
                    and supported_indices(ids,n,128) and ids.shape[2]==128 and supported_lengths(lengths,n)
                    and local is not None and local.dtype==torch.int32 and local.ndim==2
                    and local.shape[0]>=n and local.shape[1]==512 and local.stride(1)==1
                    and supported_lengths(req,n) and table.dtype==torch.int32 and table.ndim==2
                    and table.shape[0]>=n and table.stride(1)==1 and valid is not None
                    and valid.dtype==torch.bool and valid.ndim==1 and valid.numel()>=n and valid.stride(0)==1):
                launch(q,cache,ids,lengths,layer.attn_sink,layer.scale,output,kv_cache,local,req,table,valid)
                phase='capture' if torch.cuda.is_current_stream_capturing() else 'eager'
                key=(phase,n)
                if key not in hits:
                    with (logdir/f'v2-kernel-hits-{os.getpid()}.jsonl').open('a') as f:
                        f.write(json.dumps({'rank':self.rank,'batch':n,'ratio':4,'local_heads':32,'phase':phase})+'\n')
                    hits.add(key)
                return
            return previous(layer,q,kv_cache,swa_metadata,attn_metadata,swa_only,output)

        cls._forward_decode=decode
        return result
