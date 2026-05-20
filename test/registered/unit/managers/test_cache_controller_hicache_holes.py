"""Unit tests for HiCache controller hole materialization."""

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


def _install_cache_controller_stubs():
    distributed = types.ModuleType("sglang.srt.distributed")
    distributed.get_tensor_model_parallel_rank = lambda: 0
    distributed.get_tensor_model_parallel_world_size = lambda: 1

    dp_attention = types.ModuleType("sglang.srt.layers.dp_attention")
    dp_attention.get_attention_dp_rank = lambda: 0
    dp_attention.get_attention_tp_rank = lambda: 0
    dp_attention.get_attention_tp_size = lambda: 1
    dp_attention.is_dp_attention_enabled = lambda: False

    memory_pool = types.ModuleType("sglang.srt.mem_cache.memory_pool")

    class MLATokenToKVPool:
        pass

    memory_pool.MLATokenToKVPool = MLATokenToKVPool

    return patch.dict(
        sys.modules,
        {
            "sglang.srt.distributed": distributed,
            "sglang.srt.layers.dp_attention": dp_attention,
            "sglang.srt.mem_cache.memory_pool": memory_pool,
        },
    )


@contextmanager
def _patched_cache_controller_module():
    with _install_cache_controller_stubs():
        import sglang.srt.managers.cache_controller as cache_controller

        with patch.object(cache_controller.torch.distributed, "ReduceOp", _ReduceOp):
            yield cache_controller


class _ReduceOp:
    MIN = "min"


class _FakeStorage:
    def __init__(self, exists_mask=None, transfer_results=None):
        self.exists_mask = exists_mask or []
        self.transfer_results = transfer_results or []
        self.exists_calls = []
        self.get_calls = []

    def batch_exists_mask(self, keys, extra_info=None):
        self.exists_calls.append((list(keys), extra_info))
        return list(self.exists_mask)

    def batch_get_v1(self, keys, host_indices, extra_info=None):
        self.get_calls.append((list(keys), host_indices.clone(), extra_info))
        return list(self.transfer_results)

    def batch_get(self, keys, target_locations=None, target_sizes=None):
        self.get_calls.append((list(keys), target_locations, target_sizes))
        return [
            torch.tensor([i]) if result else None
            for i, result in enumerate(self.transfer_results)
        ]


class _FakeController:
    def __init__(
        self, module, *, page_size=2, storage=None, storage_supports_page_mask=False
    ):
        self.page_size = page_size
        self.storage_batch_size = 128
        self.prefetch_sync_groups = []
        self.storage_backend = storage or _FakeStorage()
        self.storage_supports_page_mask = storage_supports_page_mask
        self.host_mem_release_queue = []
        self.has_draft = False
        self._all_reduce_calls = []

        controller_cls = module.HiCacheController
        for name in (
            "_all_reduce_prefetch_groups",
            "_build_materialized_ranges",
            "_set_prefetch_masks",
            "_page_get_hole_batch",
            "_page_transfer_holes",
            "_storage_hit_query",
            "_release_unmaterialized_prefetch_pages",
        ):
            setattr(self, name, getattr(controller_cls, name).__get__(self))

        self.get_hash_str = (
            lambda tokens, last_hash: f"{last_hash or 'h'}:{','.join(map(str, tokens))}"
        )
        self.mem_pool_host = types.SimpleNamespace(
            get_dummy_flat_data_page=lambda: torch.empty(1),
            set_from_flat_data_page=lambda *args: None,
        )

    def append_host_mem_release(self, host_indices):
        if host_indices.numel() > 0:
            self.host_mem_release_queue.append(host_indices.clone())

    def _all_reduce_prefetch_groups(self, tensor, op):
        self._all_reduce_calls.append((tensor.clone(), op))


def _new_operation(module, *, token_ids=None, request_id="req"):
    token_ids = token_ids or list(range(10, 20))
    host_indices = torch.arange(len(token_ids), dtype=torch.int64)
    return module.PrefetchOperation(request_id, host_indices, token_ids)


class TestHiCacheControllerHoleMaterialization(CustomTestCase):
    def test_exists_hole_and_successful_transfer_builds_ranges(self):
        with _patched_cache_controller_module() as module:
            storage = _FakeStorage(
                exists_mask=[True, True, False, True, True],
                transfer_results=[True, True, True, True],
            )
            controller = _FakeController(module, storage=storage)
            operation = _new_operation(module)

            hashes, storage_hit_count = controller._storage_hit_query(operation)
            self.assertEqual(len(hashes), 5)
            self.assertEqual(storage_hit_count, 8)
            self.assertTrue(operation.use_hole_transfer)

            controller._page_transfer_holes(operation)

            self.assertEqual(
                [
                    (r.start_page, r.page_count, r.loaded)
                    for r in operation.materialized_ranges
                ],
                [(0, 2, True), (2, 1, False), (3, 2, True)],
            )
            self.assertEqual(operation.completed_mask, [True, True, False, True, True])
            self.assertEqual(operation.completed_tokens, 4)
            self.assertEqual(
                [call[0] for call in storage.get_calls], [hashes[:2] + hashes[3:]]
            )

    def test_transfer_failure_after_existing_pages_builds_internal_hole(self):
        with _patched_cache_controller_module() as module:
            storage = _FakeStorage(
                exists_mask=[True, True, True, True],
                transfer_results=[True, False, True, True],
            )
            controller = _FakeController(
                module, storage=storage, storage_supports_page_mask=True
            )
            operation = _new_operation(module, token_ids=list(range(8)))

            controller._storage_hit_query(operation)
            self.assertTrue(operation.use_hole_transfer)
            controller._page_transfer_holes(operation)

            self.assertEqual(
                [
                    (r.start_page, r.page_count, r.loaded)
                    for r in operation.materialized_ranges
                ],
                [(0, 1, True), (1, 1, False), (2, 2, True)],
            )
            self.assertEqual(operation.completed_tokens, 2)

    def test_trailing_miss_stays_materialized_as_missing_range(self):
        with _patched_cache_controller_module() as module:
            storage = _FakeStorage(
                exists_mask=[True, True, False],
                transfer_results=[True, True],
            )
            controller = _FakeController(module, storage=storage)
            operation = _new_operation(module, token_ids=list(range(6)))

            hashes, storage_hit_count = controller._storage_hit_query(operation)
            self.assertEqual(storage_hit_count, 4)
            controller._page_transfer_holes(operation)

            self.assertEqual(
                [
                    (r.start_page, r.page_count, r.loaded)
                    for r in operation.materialized_ranges
                ],
                [(0, 2, True), (2, 1, False)],
            )
            self.assertEqual([call[0] for call in storage.get_calls], [hashes[:2]])

    def test_prefetch_sync_group_reduces_mask_with_elementwise_min(self):
        with _patched_cache_controller_module() as module:
            storage = _FakeStorage(
                exists_mask=[True, True, True, True],
                transfer_results=[True, True, True, True],
            )
            controller = _FakeController(module, storage=storage)
            controller.prefetch_sync_groups = [object()]

            def reduce_to_rank_min(tensor, op):
                tensor.copy_(torch.minimum(tensor, torch.tensor([1, 1, 0, 1])))

            controller._all_reduce_prefetch_groups = reduce_to_rank_min
            operation = _new_operation(module, token_ids=list(range(8)))

            _, storage_hit_count = controller._storage_hit_query(operation)

            self.assertEqual(operation.exists_mask, [True, True, False, True])
            self.assertEqual(storage_hit_count, 6)
            self.assertTrue(operation.use_hole_transfer)

    def test_missing_host_pages_are_released_once(self):
        with _patched_cache_controller_module() as module:
            storage = _FakeStorage(
                exists_mask=[True, True, False, True, True],
                transfer_results=[True, True, True, True],
            )
            controller = _FakeController(module, storage=storage)
            operation = _new_operation(module)

            controller._storage_hit_query(operation)
            controller._page_transfer_holes(operation)
            controller._release_unmaterialized_prefetch_pages(operation)

            self.assertEqual(len(controller.host_mem_release_queue), 1)
            self.assertTrue(
                torch.equal(controller.host_mem_release_queue[0], torch.tensor([4, 5]))
            )


if __name__ == "__main__":
    unittest.main()
