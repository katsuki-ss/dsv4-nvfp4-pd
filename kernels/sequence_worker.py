"""Collect one receipt for each graph-captured Decode layer without changing its math."""
import functools
import json
import os
from pathlib import Path

import torch
from v2_worker import FusedWorker


class SequenceWorker(FusedWorker):
    def init_device(self):
        result = super().init_device()
        from vllm.models.deepseek_v4.nvidia import flashmla

        cls = flashmla.DeepseekV4FlashMLAAttention
        decode = cls._forward_decode
        native_dispatch = flashmla.flash_mla_with_kvcache
        recorder = {"active": False, "native": False}
        seen = set()
        output_dir = Path(os.environ["V2_KERNEL_HITS"])
        path = output_dir / f"capture-layers-r{self.rank}-{os.getpid()}.jsonl"

        @functools.wraps(native_dispatch)
        def native(*args, **kwargs):
            if recorder["active"]:
                recorder["native"] = True
            return native_dispatch(*args, **kwargs)

        @functools.wraps(decode)
        def route(layer, q, *args, **kwargs):
            if not torch.cuda.is_current_stream_capturing():
                return decode(layer, q, *args, **kwargs)
            recorder.update(active=True, native=False)
            try:
                value = decode(layer, q, *args, **kwargs)
            finally:
                recorder["active"] = False
            ratio = int(layer.compress_ratio)
            backend = "native" if recorder["native"] else ("fused-c4" if ratio == 4 else "split-swa-c128")
            key = (layer.prefix, q.shape[0], backend)
            if key not in seen:
                with path.open("a") as stream:
                    stream.write(json.dumps(dict(layer=layer.prefix, batch=q.shape[0], ratio=ratio,
                        backend=backend, rank=self.rank, pid=os.getpid())) + "\n")
                seen.add(key)
            return value

        cls._forward_decode = route
        flashmla.flash_mla_with_kvcache = native
        return result
