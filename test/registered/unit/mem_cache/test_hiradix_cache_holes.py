"""Unit tests for HiRadixCache hole-fill publication."""

import sys
import types
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

try:
    from sglang.test.test_utils import CustomTestCase
except ModuleNotFoundError as exc:
    if exc.name != "transformers":
        raise

    class CustomTestCase(unittest.TestCase):
        pass


class _StorageMedium:
    GPU = "gpu"
    CPU = "cpu"


class _ReduceOp:
    MIN = "min"
    MAX = "max"


class _FakeEvent:
    def query(self):
        return True

    def synchronize(self):
        pass


def _install_hiradix_stubs():
    kv_events = types.ModuleType("sglang.srt.disaggregation.kv_events")
    kv_events.StorageMedium = _StorageMedium
    kv_events.BlockStored = lambda *args, **kwargs: None
    kv_events.BlockRemoved = lambda *args, **kwargs: None
    kv_events.AllBlocksCleared = lambda *args, **kwargs: None

    distributed = types.ModuleType("sglang.srt.distributed")
    distributed.get_tensor_model_parallel_rank = lambda: 0
    distributed.get_tensor_model_parallel_world_size = lambda: 1

    dp_attention = types.ModuleType("sglang.srt.layers.dp_attention")
    dp_attention.get_attention_dp_rank = lambda: 0
    dp_attention.get_attention_tp_rank = lambda: 0
    dp_attention.get_attention_tp_size = lambda: 1
    dp_attention.is_dp_attention_enabled = lambda: False

    memory_pool = types.ModuleType("sglang.srt.mem_cache.memory_pool")

    class MHATokenToKVPool:
        pass

    class MLATokenToKVPool:
        pass

    class NSATokenToKVPool:
        pass

    class KVCache:
        pass

    class ReqToTokenPool:
        pass

    class HybridLinearKVPool:
        pass

    memory_pool.KVCache = KVCache
    memory_pool.ReqToTokenPool = ReqToTokenPool
    memory_pool.MHATokenToKVPool = MHATokenToKVPool
    memory_pool.MLATokenToKVPool = MLATokenToKVPool
    memory_pool.NSATokenToKVPool = NSATokenToKVPool
    memory_pool.HybridLinearKVPool = HybridLinearKVPool

    memory_pool_host = types.ModuleType("sglang.srt.mem_cache.memory_pool_host")
    memory_pool_host.MHATokenToKVPoolHost = object
    memory_pool_host.MLATokenToKVPoolHost = object

    hybrid_controller = types.ModuleType(
        "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
    )

    class HybridCacheController:
        pass

    hybrid_controller.HybridCacheController = HybridCacheController

    hybrid_assembler = types.ModuleType(
        "sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler"
    )
    hybrid_assembler.attach_hybrid_nsa_pool_to_hiradix_cache = (
        lambda *args, **kwargs: None
    )

    metrics = types.ModuleType("sglang.srt.observability.metrics_collector")

    class StorageMetricsCollector:
        def __init__(self, labels=None):
            self.labels = labels or {}

    class RadixCacheMetricsCollector:
        pass

    metrics.StorageMetricsCollector = StorageMetricsCollector
    metrics.RadixCacheMetricsCollector = RadixCacheMetricsCollector

    return patch.dict(
        sys.modules,
        {
            "sglang.srt.disaggregation.kv_events": kv_events,
            "sglang.srt.distributed": distributed,
            "sglang.srt.layers.dp_attention": dp_attention,
            "sglang.srt.mem_cache.memory_pool": memory_pool,
            "sglang.srt.mem_cache.memory_pool_host": memory_pool_host,
            "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller": hybrid_controller,
            "sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler": hybrid_assembler,
            "sglang.srt.observability.metrics_collector": metrics,
        },
    )


@contextmanager
def _patched_hiradix_module():
    with _install_hiradix_stubs():
        import sglang.srt.mem_cache.hiradix_cache as hiradix_cache

        with patch.object(hiradix_cache.torch.distributed, "ReduceOp", _ReduceOp):
            yield hiradix_cache


class _FakeHostMemPool:
    def __init__(self):
        self.freed = []

    def free(self, host_indices):
        self.freed.append(host_indices.clone())


class _FakeController:
    def __init__(self, *, load_results=None):
        self.mem_pool_host = _FakeHostMemPool()
        self.prefetch_tokens_occupied = 0
        self.released = []
        self.load_calls = []
        self.load_results = list(load_results or [])
        self._terminate_result = None

    def terminate_prefetch(self, operation):
        operation.mark_terminate()
        if self._terminate_result is not None:
            return self._terminate_result
        return operation.completed_tokens, operation.hash_value

    def append_host_mem_release(self, host_indices):
        if host_indices.numel() > 0:
            self.released.append(host_indices.clone())

    def load(self, host_indices, node_id=-1, priority=None):
        self.load_calls.append((host_indices.clone(), node_id, priority))
        if self.load_results:
            result = self.load_results.pop(0)
            return None if result is None else result.clone()
        return host_indices.clone() + 1000


class _FakeNode:
    def __init__(self, node_id=7, key_len=0, parent=None):
        self.id = node_id
        self.key = [None] * key_len
        self.parent = parent
        self.release_count = 0

    @property
    def evicted(self):
        return False

    def release_host(self):
        self.release_count += 1


class _FakeCache:
    def __init__(self, module, *, page_size=2, load_results=None):
        self.page_size = page_size
        self.cache_controller = _FakeController(load_results=load_results)
        self.ongoing_prefetch = {}
        self.ongoing_load_back = {}
        self.prefetch_hole_state_by_reqid = {}
        self.prefetch_loaded_tokens_by_reqid = {}
        self.prefetch_stop_policy = "best_effort"
        self.prefetch_timeout_config = types.SimpleNamespace(
            base=0.0,
            per_ki_token=0.0,
            max=1.0,
        )
        self.enable_storage_metrics = False
        self.metrics_collector = None
        self.storage_metrics_collector = types.SimpleNamespace(
            log_prefetched_tokens=lambda *args, **kwargs: None
        )
        self.root_node = _FakeNode(node_id=0)
        self._empty_match_result = types.SimpleNamespace(
            device_indices=torch.empty((0,), dtype=torch.int64)
        )

        cache_cls = module.HiRadixCache
        for name in (
            "_prefetch_timeout_check_linear_func",
            "_node_prefix_token_len",
            "can_terminate_prefetch",
            "check_prefetch_progress",
            "free_hole_fill_state",
            "terminate_prefetch",
            "pop_prefetch_loaded_tokens",
            "pop_prefetch_hole_state",
            "init_load_back",
        ):
            setattr(self, name, getattr(cache_cls, name).__get__(self))

    def _all_reduce_attn_groups(self, tensor, op):
        pass

    def _insert_helper_host(self, node, key, host_value, hash_value):
        self.insert_call = (node, key, host_value.clone(), list(hash_value))
        return getattr(self, "matched_length", 0)


def _new_operation(
    module, *, token_count=10, completed_mask=None, use_hole_transfer=True
):
    token_ids = list(range(100, 100 + token_count))
    host_indices = torch.arange(token_count, dtype=torch.int64)
    operation = module.PrefetchOperation("req", host_indices, token_ids)
    operation.use_hole_transfer = use_hole_transfer
    page_count = token_count // 2
    operation.all_hash_values = [f"h{i}" for i in range(page_count)]
    operation.hash_value = list(operation.all_hash_values)
    if completed_mask is None:
        completed_mask = [True] * page_count
    operation.completed_mask = list(completed_mask)
    operation.materialized_ranges = module.HiCacheController._build_materialized_ranges(
        types.SimpleNamespace(page_size=2),
        operation.completed_mask,
        operation.all_hash_values,
        operation.host_indices,
    )
    operation.materialization_done = True
    leading_pages = 0
    for completed in operation.completed_mask:
        if not completed:
            break
        leading_pages += 1
    operation.completed_tokens = leading_pages * 2
    return operation


class TestHiRadixCacheHolePublication(CustomTestCase):
    def test_no_hole_materialization_follows_existing_prefetch_path(self):
        with _patched_hiradix_module() as module:
            cache = _FakeCache(module)
            cache.matched_length = 4
            last_host_node = _FakeNode()
            operation = _new_operation(
                module,
                token_count=8,
                completed_mask=[True, True, True, True],
            )
            cache.ongoing_prefetch["req"] = (
                last_host_node,
                operation.token_ids,
                operation.host_indices,
                operation,
            )
            cache.cache_controller.prefetch_tokens_occupied = len(operation.token_ids)

            self.assertTrue(cache.check_prefetch_progress("req"))

            self.assertIsNone(cache.pop_prefetch_hole_state("req"))
            self.assertEqual(cache.pop_prefetch_loaded_tokens("req"), 4)
            self.assertEqual(cache.ongoing_prefetch, {})
            self.assertEqual(cache.cache_controller.prefetch_tokens_occupied, 0)
            self.assertEqual(last_host_node.release_count, 1)
            self.assertTrue(
                torch.equal(
                    cache.cache_controller.mem_pool_host.freed[0], torch.arange(4)
                )
            )

    def test_internal_hole_publishes_state_and_only_exposes_leading_prefix(self):
        with _patched_hiradix_module() as module:
            cache = _FakeCache(module)
            cache.matched_length = 0
            operation = _new_operation(
                module,
                token_count=10,
                completed_mask=[True, True, False, True, True],
            )
            cache.ongoing_prefetch["req"] = (
                _FakeNode(),
                operation.token_ids,
                operation.host_indices,
                operation,
            )

            self.assertTrue(cache.check_prefetch_progress("req"))
            state = cache.pop_prefetch_hole_state("req")

            self.assertIsNotNone(state)
            self.assertEqual(state.original_prefix_token_len, 10)
            self.assertEqual(state.first_loaded_token_len, 4)
            self.assertEqual(
                [(r.start_page, r.page_count, r.loaded) for r in state.ranges],
                [(0, 2, True), (2, 1, False), (3, 2, True)],
            )
            self.assertIsNotNone(state.ranges[2].host_indices)
            self.assertTrue(
                torch.equal(state.ranges[2].host_indices, torch.arange(6, 10))
            )
            self.assertEqual(cache.pop_prefetch_loaded_tokens("req"), 8)

    def test_hole_state_ranges_are_absolute_after_existing_host_prefix(self):
        with _patched_hiradix_module() as module:
            cache = _FakeCache(module)
            cache.matched_length = 0
            operation = _new_operation(
                module,
                token_count=8,
                completed_mask=[True, False, True, True],
            )
            last_host_node = _FakeNode(node_id=17, key_len=4, parent=cache.root_node)
            cache.ongoing_prefetch["req"] = (
                last_host_node,
                operation.token_ids,
                operation.host_indices,
                operation,
            )

            self.assertTrue(cache.check_prefetch_progress("req"))
            state = cache.pop_prefetch_hole_state("req")

            self.assertEqual(state.first_loaded_token_len, 6)
            self.assertEqual(state.original_prefix_token_len, 12)
            self.assertEqual(
                [(r.start_page, r.page_count, r.loaded) for r in state.ranges],
                [(2, 1, True), (3, 1, False), (4, 2, True)],
            )

    def test_init_load_back_keeps_loaded_suffix_until_scheduler_consumes_it(self):
        with _patched_hiradix_module() as module:
            cache = _FakeCache(module, load_results=[torch.tensor([100, 101])])
            operation = _new_operation(
                module,
                token_count=8,
                completed_mask=[True, False, True, True],
            )
            state = module.HoleFillState(
                ranges=operation.materialized_ranges,
                original_prefix_token_len=8,
                first_loaded_token_len=2,
            )
            req = types.SimpleNamespace(
                hole_fill_state=state,
                prefix_indices=torch.tensor([10, 11], dtype=torch.int64),
                host_hit_length=2,
            )
            last_node = _FakeNode(node_id=13)

            device_indices, returned_node = cache.init_load_back(
                module.InitLoadBackParams(
                    best_match_node=last_node,
                    host_hit_length=req.host_hit_length,
                    req=req,
                )
            )

            self.assertTrue(torch.equal(device_indices, torch.tensor([100, 101])))
            self.assertIs(returned_node, last_node)
            self.assertEqual(len(cache.cache_controller.load_calls), 1)
            self.assertTrue(
                torch.equal(
                    cache.cache_controller.load_calls[0][0], torch.tensor([0, 1])
                )
            )
            self.assertIsNone(state.ranges[0].host_indices)
            self.assertTrue(
                torch.equal(state.ranges[2].host_indices, torch.arange(4, 8))
            )

            req.prefix_indices = torch.tensor(
                [10, 11, 20, 21, 22, 23], dtype=torch.int64
            )
            device_indices, _ = cache.init_load_back(
                module.InitLoadBackParams(
                    best_match_node=last_node,
                    host_hit_length=req.host_hit_length,
                    req=req,
                )
            )

            self.assertTrue(torch.equal(device_indices, torch.arange(1004, 1006)))
            self.assertTrue(
                torch.equal(cache.cache_controller.load_calls[1][0], torch.arange(4, 6))
            )
            self.assertTrue(
                torch.equal(state.ranges[2].host_indices, torch.arange(6, 8))
            )

    def test_request_abort_releases_pending_hole_fill_host_pages(self):
        with _patched_hiradix_module() as module:
            cache = _FakeCache(module)
            operation = _new_operation(
                module,
                token_count=10,
                completed_mask=[True, False, True, True, False],
            )
            state = module.HoleFillState(ranges=operation.materialized_ranges)

            cache.free_hole_fill_state(state)

            self.assertEqual(
                [
                    freed.tolist()
                    for freed in cache.cache_controller.mem_pool_host.freed
                ],
                [[0, 1], [4, 5, 6, 7]],
            )
            self.assertIsNone(state.ranges[0].host_indices)
            self.assertIsNone(state.ranges[2].host_indices)


if __name__ == "__main__":
    unittest.main()
