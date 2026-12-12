"""Optional Prefill read policy for LMCache MP 0.5.7.post1."""

from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
from lmcache.integration.vllm.lmcache_mp_metadata import LMCacheMPRequestState
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.v1.request import RequestStatus


class SelectiveLMCacheMPConnector(LMCacheMPConnector):
    """A gateway estimate may suppress a lookup, never manufacture a cache hit."""

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        hint = (request.kv_transfer_params or {}).get("dsv4_prefix_tokens")
        chunk = self.scheduler_adapter.lmcache_tokens_per_chunk
        tracker = self.request_trackers.get(request.request_id)
        if (self._eager_prefetch or request.resumable or request.status == RequestStatus.PREEMPTED
                or type(hint) is not int or not 0 <= hint < request.num_prompt_tokens
                or hint % chunk or (tracker is not None and not getattr(tracker, "_selective_skip", False))):
            return super().get_num_new_matched_tokens(request, num_computed_tokens)

        aligned = num_computed_tokens // self._hit_alignment_tokens * self._hit_alignment_tokens
        local = aligned // chunk * chunk
        if tracker is not None:
            if tracker.state != LMCacheMPRequestState.BYPASS_LMCACHE:
                return super().get_num_new_matched_tokens(request, num_computed_tokens)
            # Admission can retry after the local prefix shrinks. No lookup was
            # submitted, so it is safe to reconsider our own bypass only.
            if hint > local:
                tracker._selective_skip = False
                tracker.state = LMCacheMPRequestState.PREFETCHING
                tracker.num_stored_tokens = tracker.num_vllm_hit_tokens = 0
        if hint > local:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)

        tracker = self._get_or_create_request_tracker(request)
        tracker._selective_skip = True
        tracker.num_vllm_hit_tokens = aligned
        # Match the normal APC-covered lookup boundary. New complete chunks
        # can still be stored once update_state_after_alloc moves us to READY.
        tracker.num_stored_tokens = local
        tracker.state = LMCacheMPRequestState.BYPASS_LMCACHE
        return 0, False


# MultiConnector resolves external classes by module path at startup, but
# reconstructs cross-process stats by class name in the API server.
KVConnectorFactory.register_connector(
    SelectiveLMCacheMPConnector.__name__, __name__, SelectiveLMCacheMPConnector.__name__
)
