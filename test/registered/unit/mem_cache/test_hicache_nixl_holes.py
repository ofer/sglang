import importlib
import os
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class CustomTestCase(unittest.TestCase):
    pass


class _FakeRegistration:
    def create_query_tuples(self, key, mem_type, file_manager=None):
        return [(0, 0, 0, key)]


class _FakeAgent:
    def __init__(self, query_results=None):
        self.query_results = query_results or []
        self.query_calls = []

    def query_memory(self, tuples, backend_name, mem_type=None):
        self.query_calls.append((tuples, backend_name, mem_type))
        return self.query_results


class _FakeHostPool:
    page_size = 1

    def __init__(self, components_per_page=1):
        self.components_per_page = components_per_page
        self.copied_pages = []

    def get_page_buffer_meta(self, host_indices):
        component_count = len(host_indices) * self.components_per_page
        return list(range(100, 100 + component_count)), [1] * component_count

    def set_from_flat_data_page(self, page_offset, data_page):
        self.copied_pages.append((int(page_offset), data_page.clone()))


class TestHiCacheStorageBatchExistsMask(CustomTestCase):
    def test_default_batch_exists_mask_wraps_longest_prefix(self):
        from sglang.srt.mem_cache.hicache_storage import HiCacheStorage

        class PrefixOnlyStorage(HiCacheStorage):
            def batch_exists(self, keys, extra_info=None):
                return 2

            def get(self, key, target_location=None, target_sizes=None):
                raise NotImplementedError

            def batch_get(self, keys, target_locations=None, target_sizes=None):
                raise NotImplementedError

            def set(self, key, value=None, target_location=None, target_sizes=None):
                raise NotImplementedError

            def batch_set(
                self, keys, values=None, target_locations=None, target_sizes=None
            ):
                raise NotImplementedError

            def exists(self, key):
                raise NotImplementedError

        storage = PrefixOnlyStorage()

        self.assertEqual(
            storage.batch_exists_mask(["A", "B", "C", "D"]),
            [True, True, False, False],
        )


class TestHiCacheFileHoleReporting(CustomTestCase):
    def test_file_batch_exists_mask_preserves_internal_holes(self):
        from sglang.srt.mem_cache.hicache_storage import (
            HiCacheFile,
            HiCacheStorageConfig,
        )

        config = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=False,
            enable_storage_metrics=False,
            is_page_first_layout=False,
            model_name="test-model",
        )
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            os.environ, {"SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR": temp_dir}
        ):
            storage = HiCacheFile(config)
            storage.set("A", torch.tensor([1], dtype=torch.uint8))
            storage.set("C", torch.tensor([3], dtype=torch.uint8))

            self.assertEqual(
                storage.batch_exists_mask(["A", "B", "C", "D"]),
                [True, False, True, False],
            )
            self.assertEqual(storage.batch_exists(["A", "B", "C", "D"]), 1)


class TestHiCacheNixlHoleReporting(CustomTestCase):
    def _import_hicache_nixl(self):
        try:
            from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl

            return HiCacheNixl
        except ImportError as exc:
            if "NIXL" not in str(exc) and "nixl" not in str(exc):
                raise

        fake_api = types.ModuleType("nixl._api")
        fake_api.nixl_agent = lambda *args, **kwargs: None
        fake_api.nixl_agent_config = lambda *args, **kwargs: None
        fake_nixl = types.ModuleType("nixl")
        fake_nixl.__path__ = []
        with patch.dict(
            "sys.modules",
            {
                "nixl": fake_nixl,
                "nixl._api": fake_api,
            },
        ):
            module = importlib.import_module(
                "sglang.srt.mem_cache.storage.nixl.hicache_nixl"
            )
        return module.HiCacheNixl

    def _new_nixl(self, *, is_zero_copy=True, is_mla_model=True, query_results=None):
        HiCacheNixl = self._import_hicache_nixl()
        storage = HiCacheNixl.__new__(HiCacheNixl)
        storage.is_zero_copy = is_zero_copy
        storage.is_mla_model = is_mla_model
        storage.config_suffix = "_model_0_1"
        storage.registration = _FakeRegistration()
        storage.agent = _FakeAgent(query_results)
        storage.backend_selector = SimpleNamespace(
            backend_name="OBJ",
            mem_type="OBJ",
        )
        storage.file_manager = None
        storage.mem_pool_host = _FakeHostPool(1 if is_mla_model else 2)
        return storage

    def test_batch_exists_mask_preserves_internal_holes(self):
        storage = self._new_nixl(
            is_zero_copy=True,
            is_mla_model=True,
            query_results=[object(), object(), None, object()],
        )

        self.assertEqual(
            storage.batch_exists_mask(["A", "B", "C", "D"]),
            [True, True, False, True],
        )
        self.assertEqual(storage.batch_exists(["A", "B", "C", "D"]), 2)

    def test_non_mla_page_requires_both_k_and_v_to_exist(self):
        storage = self._new_nixl(
            is_zero_copy=True,
            is_mla_model=False,
            query_results=[
                object(),
                object(),
                object(),
                None,
                None,
                object(),
                object(),
                object(),
            ],
        )

        self.assertEqual(
            storage.batch_exists_mask(["A", "B", "C", "D"]),
            [True, False, False, True],
        )

    def test_non_mla_batch_get_maps_key_failures_to_page_failures(self):
        storage = self._new_nixl(is_zero_copy=True, is_mla_model=False)
        storage._execute_transfers_per_key = lambda dest, keys, direction: [
            True,
            True,
            True,
            False,
            False,
            True,
        ]

        self.assertEqual(
            storage.batch_get_v1(["A", "B", "C"], torch.arange(3)),
            [True, False, False],
        )

    def test_non_zero_copy_batch_get_copies_successful_pages_after_a_failure(self):
        storage = self._new_nixl(is_zero_copy=False, is_mla_model=True)
        target_tensors = [torch.tensor([10]), torch.tensor([20]), torch.tensor([30])]
        storage._execute_transfers_per_key = lambda dest, keys, direction: [
            True,
            False,
            True,
        ]
        storage.mem_pool_host.page_size = 1
        storage.mem_pool_host.get_dummy_flat_data_page = lambda: target_tensors.pop(0)

        self.assertEqual(
            storage.batch_get_v1(["A", "B", "C"], torch.arange(3)),
            [True, False, True],
        )
        self.assertEqual(
            [page_offset for page_offset, _ in storage.mem_pool_host.copied_pages],
            [0, 2],
        )


if __name__ == "__main__":
    unittest.main()
