"""Explicit worker selection scopes this override to one evaluation process."""
import functools
import json
import os
from pathlib import Path
import torch
from vllm.v1.worker.gpu_worker import Worker
from opt_attention import supported_cache, supported_indices, supported_lengths
from opt_runtime import Launcher, MAX_DECODE_BATCH


class OptWorker(Worker):
    def init_device(self):
        rv = super().init_device()
        if torch.cuda.get_device_capability() != (9, 0) or self.vllm_config.model_config.max_model_len > 4096:
            return rv
        from vllm.models.deepseek_v4.nvidia.flashmla import DeepseekV4FlashMLAAttention
        cls = DeepseekV4FlashMLAAttention
        original = cls._forward_decode
        logdir = Path(os.environ['OPT_KERNEL_HITS'])
        seen = set()
        split_decode = Launcher()
        @functools.wraps(original)
        def decode(layer, q, kv_cache, swa_metadata, attn_metadata, swa_only, output):
            n = q.shape[0]
            ratio = layer.compress_ratio
            extra = ratio == 128
            k = layer.swa_cache_layer.kv_cache
            ids, lengths = swa_metadata.decode_swa_indices, swa_metadata.decode_swa_lens
            eids, elens = None, None
            if extra and attn_metadata is not None:
                eids, elens = attn_metadata.c128a_global_decode_topk_indices, attn_metadata.c128a_decode_topk_lens
            if (ratio in (1, 128) and swa_only == (ratio == 1)
                    and 1 <= n <= MAX_DECODE_BATCH and n == swa_metadata.num_decodes
                    and layer.n_local_heads == 32 and layer.padded_heads == 64
                    and q.shape[1:] == (64, 512) and output.shape == q.shape
                    and q.stride()[1:] == (512, 1) and output.stride()[1:] == (512, 1)
                    and q.dtype == output.dtype == torch.bfloat16
                    and layer.attn_sink.dtype == torch.float32 and layer.attn_sink.is_contiguous()
                    and supported_cache(k) and supported_indices(ids, n, 128) and ids.shape[2] == 128
                    and supported_lengths(lengths, n)
                    and (not extra or (attn_metadata is not None and attn_metadata.max_seq_len <= 4096
                                      and supported_cache(kv_cache) and supported_indices(eids, n, 32)
                                      and supported_lengths(elens, n)))):
                split_decode(q, k, ids, lengths, layer.attn_sink, layer.scale, output,
                             kv_cache if extra else None, eids, elens)
                phase = 'capture' if torch.cuda.is_current_stream_capturing() else 'eager'
                key = (phase, n, ratio)
                if key not in seen:
                    with (logdir / f'opt-kernel-hits-{os.getpid()}.jsonl').open('a') as stream:
                        stream.write(json.dumps({'rank':self.rank,'batch':n,'ratio':ratio,'local_heads':32,'phase':phase}) + '\n')
                    seen.add(key)
                return
            return original(layer, q, kv_cache, swa_metadata, attn_metadata, swa_only, output)
        cls._forward_decode = decode
        return rv
