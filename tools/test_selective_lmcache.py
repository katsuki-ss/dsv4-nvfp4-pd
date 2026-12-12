"""CPU-only connector checks with the project's vLLM and LMCache MP dependencies."""

from types import SimpleNamespace
from unittest.mock import patch
import unittest
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector

from lmcache.integration.vllm.lmcache_mp_metadata import LMCacheMPRequestMetadata
from selective_lmcache import (LMCacheMPConnector, LMCacheMPRequestState, RequestStatus,
                               SelectiveLMCacheMPConnector)


class SelectiveLookupTests(unittest.TestCase):
    def setUp(self):
        connector = object.__new__(SelectiveLMCacheMPConnector)
        connector.request_trackers = {}
        connector.scheduler_adapter = SimpleNamespace(lmcache_tokens_per_chunk=256)
        connector.lazy_offload = connector._eager_prefetch = False
        connector._hit_alignment_tokens = 256
        connector._mamba_relocation_window = 0
        self.connector = connector
        self.req = SimpleNamespace(request_id="example", kv_transfer_params={}, num_prompt_tokens=768,
                                   status=RequestStatus.WAITING, resumable=False, cache_salt="salt",
                                   all_token_ids=list(range(768)), mm_features=[], sampling_params=None)

    def check_store(self, local, hint, start):
        self.req.kv_transfer_params["dsv4_prefix_tokens"] = hint
        for _ in range(2):
            self.assertEqual(self.connector.get_num_new_matched_tokens(self.req, local), (0, False))
        tracker = self.connector.request_trackers["example"]
        self.assertEqual(tracker.state, LMCacheMPRequestState.BYPASS_LMCACHE)
        blocks = SimpleNamespace(get_block_ids=lambda: ([21, 22, 23],))
        self.connector.update_state_after_alloc(self.req, blocks, 0)
        self.assertEqual(tracker.state, LMCacheMPRequestState.READY)
        tracker.increase_num_scheduled_tokens(768 - local)
        metadata = LMCacheMPRequestMetadata.GetStoreMetadata(tracker, 256, [256])
        self.assertEqual((metadata.direction, metadata.op.start, metadata.op.end), ("STORE", start, 768))

    def test_cold_store(self):
        self.check_store(0, 0, 0)

    def test_serialized_stats(self):
        name = SelectiveLMCacheMPConnector.__name__
        result = MultiConnector.build_kv_connector_stats({name: {}})
        self.assertIn(name, result.data)

    def test_local_hit_store(self):
        self.check_store(512, 256, 512)

    @patch.object(LMCacheMPConnector, "get_num_new_matched_tokens", return_value=(None, True))
    def test_fallback(self, lookup):
        for hint in (None, -1, True, 255, 256, 768, "256"):
            self.req.kv_transfer_params = {} if hint is None else {"dsv4_prefix_tokens": hint}
            self.assertEqual(self.connector.get_num_new_matched_tokens(self.req, 0), (None, True))
        self.req.kv_transfer_params = {"dsv4_prefix_tokens": 0}
        self.req.status = RequestStatus.PREEMPTED
        self.assertEqual(self.connector.get_num_new_matched_tokens(self.req, 0), (None, True))
        self.assertEqual(lookup.call_count, 8)

    @patch.object(LMCacheMPConnector, "get_num_new_matched_tokens", return_value=(None, True))
    def test_apc_shrink(self, lookup):
        self.req.kv_transfer_params = {"dsv4_prefix_tokens": 256}
        self.assertEqual(self.connector.get_num_new_matched_tokens(self.req, 256), (0, False))
        self.assertEqual(self.connector.get_num_new_matched_tokens(self.req, 0), (None, True))
        self.assertEqual(self.connector.request_trackers["example"].num_stored_tokens, 0)
        lookup.assert_called_once()


if __name__ == "__main__":
    unittest.main()
