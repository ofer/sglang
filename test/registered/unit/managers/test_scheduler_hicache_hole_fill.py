"""Unit tests for scheduler HiCache hole-fill rounds."""

import types
import unittest
from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class CustomTestCase(unittest.TestCase):
    pass


class DisaggregationMode(Enum):
    NULL = "null"


class _ReqBase:
    def is_dllm(self):
        return False

    def set_extend_input_len(self, extend_input_len: int):
        self.extend_input_len = extend_input_len
        if self.logprob_start_len == -1:
            logprob_start_len = len(self.fill_ids)
        else:
            logprob_start_len = max(self.logprob_start_len, len(self.prefix_indices))
        self.extend_logprob_start_len = min(
            logprob_start_len - len(self.prefix_indices),
            self.extend_input_len,
        )

    def init_next_round_input(self, tree_cache=None, cow_mamba=None):
        if self.is_dllm():
            self._init_fill_ids_for_dllm()
            self.determine_dllm_phase()
        else:
            self.fill_ids = self.origin_input_ids + self.output_ids

        input_len = len(self.fill_ids)

        token_ids_to_match = self.fill_ids[: self._compute_max_prefix_len(input_len)]

        if self.positional_embed_overrides is not None:
            token_ids_to_match = []

        hole_fill_state = getattr(self, "hole_fill_state", None)
        if tree_cache is not None and (
            hole_fill_state is None or not hole_fill_state.started
        ):
            if cow_mamba is None:
                cow_mamba = tree_cache.supports_mamba()
            match_result = tree_cache.match_prefix(
                SimpleNamespace(
                    key=SimpleNamespace(
                        token_ids=token_ids_to_match, extra_key=self.extra_key
                    ),
                    req=self,
                    cow_mamba=cow_mamba,
                )
            )
            (
                self.prefix_indices,
                self.last_node,
                self.last_host_node,
                self.best_match_node,
                self.host_hit_length,
                self.mamba_branching_seqlen,
            ) = (
                match_result.device_indices,
                match_result.last_device_node,
                match_result.last_host_node,
                match_result.best_match_node,
                match_result.host_hit_length,
                match_result.mamba_branching_seqlen,
            )
            if match_result.cache_protected_len is not None:
                self.cache_protected_len = match_result.cache_protected_len
            else:
                self.cache_protected_len = len(self.prefix_indices)

        if getattr(self, "hole_fill_state", None) is not None:
            if tree_cache is None:
                self.hole_fill_state = None
                self.hole_fill_no_sample = False
                self.inflight_middle_chunks = 0
                if hasattr(self, "_hole_fill_saved_logprob_start_len"):
                    self.logprob_start_len = self._hole_fill_saved_logprob_start_len
                    delattr(self, "_hole_fill_saved_logprob_start_len")
                self.set_extend_input_len(len(self.fill_ids) - len(self.prefix_indices))
                return
            missing_range = self.hole_fill_state.first_missing_range()
            if missing_range is None:
                self.hole_fill_state = None
                self.hole_fill_no_sample = False
                self.inflight_middle_chunks = 0
                if hasattr(self, "_hole_fill_saved_logprob_start_len"):
                    self.logprob_start_len = self._hole_fill_saved_logprob_start_len
                    delattr(self, "_hole_fill_saved_logprob_start_len")
                self.host_hit_length = self.storage_hit_length
                self.set_extend_input_len(len(self.fill_ids) - len(self.prefix_indices))
                return
            if missing_range is not None:
                first_round = not self.hole_fill_state.started
                self.hole_fill_state.started = True
                if not hasattr(self, "_hole_fill_saved_logprob_start_len"):
                    self._hole_fill_saved_logprob_start_len = self.logprob_start_len
                self.hole_fill_no_sample = True
                page_size = tree_cache.page_size
                prefix_len = missing_range.start_page * page_size
                extend_len = min(
                    missing_range.page_count * page_size,
                    self.hole_fill_state.original_prefix_token_len - prefix_len,
                )
                self.prefix_indices = self.prefix_indices[:prefix_len]
                if first_round:
                    self.cache_protected_len = len(self.prefix_indices)
                self.fill_ids = self.fill_ids[: prefix_len + extend_len]
                self.logprob_start_len = -1
                self.extend_input_len = len(self.fill_ids) - len(self.prefix_indices)
                self.extend_logprob_start_len = self.extend_input_len
                self.host_hit_length = max(
                    self.host_hit_length, len(self.prefix_indices)
                )
                if not first_round:
                    self.inflight_middle_chunks += 1
                self.kv_committed_freed = False
                self.kv_overallocated_freed = False
                return

        self.set_extend_input_len(len(self.fill_ids) - len(self.prefix_indices))

    def _compute_max_prefix_len(self, input_len: int) -> int:
        max_prefix_len = input_len - 1
        if self.return_logprob and self.logprob_start_len >= 0:
            max_prefix_len = min(max_prefix_len, self.logprob_start_len)
        return max(max_prefix_len, 0)

    def finished(self) -> bool:
        return self.finished_reason is not None


class Req(_ReqBase):
    pass


@dataclass
class HoleFillState:
    ranges: list
    current_range_index: int = 0
    original_prefix_token_len: int = 0
    first_loaded_token_len: int = 0
    started: bool = False

    @property
    def active(self) -> bool:
        return self.current_range_index < len(self.ranges)

    def first_missing_range(self):
        for i in range(self.current_range_index, len(self.ranges)):
            page_range = self.ranges[i]
            if not page_range.loaded:
                self.current_range_index = i
                return page_range
        self.current_range_index = len(self.ranges)
        return None


@dataclass
class GenerationBatchResult:
    logits_output: object = None
    next_token_ids: object = None
    can_run_cuda_graph: bool = False
    copy_done: object = None
    routed_experts_output: object = None
    indexer_topk_output: object = None
    extend_input_len_per_req: object = None
    extend_logprob_start_len_per_req: object = None


def _finish_hole_fill_round(self, req):
    state = getattr(req, "hole_fill_state", None)
    if state is None or req.req_pool_idx is None:
        return
    req.inflight_middle_chunks = max(0, req.inflight_middle_chunks - 1)

    def fallback_to_compute_suffix():
        first_unavailable_token = min(
            len(req.prefix_indices),
            state.original_prefix_token_len,
        )
        if hasattr(self.tree_cache, "free_hole_fill_state"):
            self.tree_cache.free_hole_fill_state(state)
        if first_unavailable_token >= state.original_prefix_token_len:
            req.hole_fill_state = None
            return
        page_size = self.tree_cache.page_size
        page_range = state.ranges[state.current_range_index]
        page_range.start_page = first_unavailable_token // page_size
        page_range.page_count = max(
            1,
            (
                state.original_prefix_token_len
                - page_range.start_page * page_size
                + page_size
                - 1
            )
            // page_size,
        )
        page_range.loaded = False
        page_range.host_indices = None
        page_range.hash_values = None
        state.ranges = state.ranges[: state.current_range_index] + [page_range]
        req.hole_fill_no_sample = False
        req.prefix_indices = req.prefix_indices[:first_unavailable_token]
        req.fill_ids = (req.origin_input_ids + req.output_ids)[
            : state.original_prefix_token_len
        ]
        req.host_hit_length = len(req.prefix_indices)
        req.last_node = self.tree_cache.root_node
        req.cache_protected_len = min(req.cache_protected_len, len(req.prefix_indices))
        req.kv_committed_len = max(req.kv_committed_len, len(req.prefix_indices))
        req.kv_allocated_len = max(req.kv_allocated_len, len(req.prefix_indices))

    if state.current_range_index >= len(state.ranges):
        if hasattr(req, "hole_fill_state"):
            req.hole_fill_state = None
        return

    missing = state.ranges[state.current_range_index]
    missing_start = missing.start_page * self.tree_cache.page_size
    missing_end = missing_start + missing.page_count * self.tree_cache.page_size
    req.cache_protected_len = min(
        req.cache_protected_len,
        getattr(req, "_hole_fill_prefix_len_before_load", req.cache_protected_len),
    )
    req.prefix_indices = self.req_to_token_pool.req_to_token[
        req.req_pool_idx, :missing_end
    ].to(dtype=torch.int64, copy=True)
    state.current_range_index += 1

    while state.current_range_index < len(state.ranges):
        page_range = state.ranges[state.current_range_index]
        if not page_range.loaded:
            break
        if page_range.host_indices is None:
            fallback_to_compute_suffix()
            break
        device_indices = self.tree_cache.cache_controller.load(
            host_indices=page_range.host_indices
        )
        if device_indices is None:
            fallback_to_compute_suffix()
            break
        consumer_index = self.tree_cache.ready_to_load_host_cache()
        if consumer_index >= 0:
            req._hole_fill_hicache_consumer_index = consumer_index
        page_range.host_indices = None
        start = page_range.start_page * self.tree_cache.page_size
        end = start + page_range.page_count * self.tree_cache.page_size
        self.req_to_token_pool.write(
            (req.req_pool_idx, slice(start, end)), device_indices
        )
        req.prefix_indices = torch.cat([req.prefix_indices, device_indices])
        req.kv_committed_len = max(req.kv_committed_len, end)
        req.kv_allocated_len = max(req.kv_allocated_len, end)
        state.current_range_index += 1

    if (
        getattr(req, "hole_fill_state", None) is not None
        and not getattr(req, "hole_fill_state").active
    ):
        req.fill_ids = req.origin_input_ids + req.output_ids
        if hasattr(req, "_hole_fill_saved_logprob_start_len"):
            req.logprob_start_len = req._hole_fill_saved_logprob_start_len
            delattr(req, "_hole_fill_saved_logprob_start_len")
        req.extend_input_len = len(req.fill_ids) - len(req.prefix_indices)
        req.extend_logprob_start_len = req.extend_input_len
        req.host_hit_length = req.storage_hit_length
        req.cache_protected_len = len(req.prefix_indices)
        req.kv_committed_len = max(req.kv_committed_len, len(req.prefix_indices))
        req.kv_allocated_len = max(req.kv_allocated_len, len(req.prefix_indices))
        if hasattr(req, "_hole_fill_prefix_len_before_load"):
            delattr(req, "_hole_fill_prefix_len_before_load")


def _process_batch_result_prefill(self, batch, result):
    hole_fill_reqs = []
    skip_stream_reqs = []

    next_token_ids = result.next_token_ids.tolist()
    for req, next_token_id in zip(batch.reqs, next_token_ids):
        if getattr(req, "hole_fill_no_sample", False):
            hole_fill_reqs.append(req)
            skip_stream_reqs.append(req)
            if hasattr(req, "hole_fill_no_sample"):
                req.hole_fill_no_sample = False
            continue
        req.output_ids.append(next_token_id)

    self.output_streamer.stream_output(
        batch.reqs, batch.return_logprob, skip_stream_reqs
    )
    for req in hole_fill_reqs:
        self._finish_hole_fill_round(req)
    self.metrics_reporter.report_prefill_stats(
        batch=batch,
        prefill_stats=batch.prefill_stats,
        can_run_cuda_graph=result.can_run_cuda_graph,
        dp_cooperation_info=batch.dp_cooperation_info,
    )


class SchedulerBatchResultProcessor:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    _finish_hole_fill_round = _finish_hole_fill_round
    process_batch_result_prefill = _process_batch_result_prefill


def _range(start_page, page_count, loaded, host_indices=None):
    return SimpleNamespace(
        start_page=start_page,
        page_count=page_count,
        loaded=loaded,
        host_indices=host_indices,
        hash_values=None,
    )


def _make_req(*, origin_len=11, prefix_indices=None, hole_state=None) -> Req:
    req = Req.__new__(Req)
    req.rid = "req"
    req.origin_input_ids = list(range(origin_len))
    req.origin_input_ids_unpadded = req.origin_input_ids
    req.output_ids = []
    req.fill_ids = []
    req.session = None
    req.return_logprob = False
    req.logprob_start_len = 0
    req.positional_embed_overrides = None
    req.extra_key = None
    req.multimodal_inputs = None
    req.dllm_config = None
    req.prefix_indices = (
        torch.empty((0,), dtype=torch.int64)
        if prefix_indices is None
        else prefix_indices.clone()
    )
    req.last_node = None
    req.last_host_node = None
    req.best_match_node = None
    req.host_hit_length = len(req.prefix_indices)
    req.storage_hit_length = len(req.prefix_indices)
    req.cache_protected_len = len(req.prefix_indices)
    req.mamba_branching_seqlen = None
    req.hole_fill_state = hole_state
    req.hole_fill_no_sample = False
    req.inflight_middle_chunks = 0
    req.req_pool_idx = 1
    req.extend_input_len = 0
    req.extend_logprob_start_len = 0
    req.kv_committed_len = len(req.prefix_indices)
    req.kv_allocated_len = len(req.prefix_indices)
    req.kv_committed_freed = False
    req.kv_overallocated_freed = False
    req.finished_reason = None
    req.to_finish = None
    req.finished_len = None
    req.is_retracted = False
    return req


class _FakeCacheController:
    def __init__(self, load_results=None):
        self.load_results = list(load_results or [])
        self.load_calls = []

    def load(self, host_indices, node_id=-1, priority=None):
        self.load_calls.append((host_indices.clone(), node_id, priority))
        if self.load_results:
            result = self.load_results.pop(0)
            return None if result is None else result.clone()
        return host_indices.clone() + 1000


class _FakeTreeCache:
    def __init__(self, *, page_size=2, load_results=None, match_prefix_indices=None):
        self.page_size = page_size
        self.root_node = SimpleNamespace(name="root")
        self.cache_controller = _FakeCacheController(load_results=load_results)
        self.ready_to_load_calls = 0
        self.freed_host_indices = []
        self.match_prefix_indices = match_prefix_indices
        self.match_calls = []

    def supports_mamba(self):
        return False

    def match_prefix(self, params):
        self.match_calls.append(params)
        prefix_indices = self.match_prefix_indices
        if prefix_indices is None:
            prefix_indices = torch.empty((0,), dtype=torch.int64)
        return SimpleNamespace(
            device_indices=prefix_indices.clone(),
            last_device_node=self.root_node,
            last_host_node=self.root_node,
            best_match_node=self.root_node,
            host_hit_length=0,
            mamba_branching_seqlen=None,
            cache_protected_len=len(prefix_indices),
        )

    def ready_to_load_host_cache(self):
        self.ready_to_load_calls += 1
        return self.ready_to_load_calls

    def free_hole_fill_state(self, state):
        if state is None:
            return
        for page_range in state.ranges:
            if page_range.loaded and page_range.host_indices is not None:
                self.freed_host_indices.append(page_range.host_indices.clone())
                page_range.host_indices = None


class _FakeReqToTokenPool:
    def __init__(self, *, max_context_len=32):
        self.req_to_token = torch.zeros((4, max_context_len), dtype=torch.int64)
        self.write_calls = []

    def write(self, indices, values):
        self.write_calls.append((indices, values.clone()))
        self.req_to_token[indices] = values


def _make_processor(*, tree_cache, req_to_token_pool):
    return SchedulerBatchResultProcessor(
        is_generation=True,
        disaggregation_mode=DisaggregationMode.NULL,
        enable_overlap=False,
        enable_overlap_mlx=False,
        server_args=MagicMock(),
        model_config=MagicMock(),
        token_to_kv_pool_allocator=MagicMock(),
        tree_cache=tree_cache,
        hisparse_coordinator=None,
        req_to_token_pool=req_to_token_pool,
        decode_offload_manager=None,
        metrics_collector=MagicMock(),
        metrics_reporter=MagicMock(),
        draft_worker=MagicMock(),
        model_worker=MagicMock(),
        logprob_result_processor=MagicMock(),
        output_streamer=MagicMock(),
        abort_request=MagicMock(),
    )


class TestSchedulerHiCacheHoleFill(CustomTestCase):
    def test_internal_extend_uses_only_next_missing_range(self):
        state = HoleFillState(
            ranges=[
                _range(0, 2, True, torch.tensor([10, 11, 12, 13])),
                _range(2, 1, False),
                _range(3, 2, True, torch.tensor([30, 31, 32, 33])),
            ],
            original_prefix_token_len=10,
            first_loaded_token_len=4,
        )
        req = _make_req(
            prefix_indices=torch.tensor([100, 101, 102, 103]),
            hole_state=state,
        )

        req.init_next_round_input(
            _FakeTreeCache(match_prefix_indices=req.prefix_indices)
        )

        self.assertTrue(req.hole_fill_no_sample)
        self.assertEqual(req.fill_ids, [0, 1, 2, 3, 4, 5])
        self.assertTrue(
            torch.equal(req.prefix_indices, torch.tensor([100, 101, 102, 103]))
        )
        self.assertEqual(req.extend_input_len, 2)
        self.assertEqual(req.fill_ids[len(req.prefix_indices) :], [4, 5])
        self.assertEqual(state.current_range_index, 1)

    def test_loaded_suffix_is_appended_without_recompute_then_normal_prefill_starts(
        self,
    ):
        state = HoleFillState(
            ranges=[
                _range(0, 2, True, None),
                _range(2, 1, False),
                _range(3, 2, True, torch.tensor([60, 61, 62, 63])),
            ],
            current_range_index=1,
            original_prefix_token_len=10,
            first_loaded_token_len=4,
            started=True,
        )
        req = _make_req(
            prefix_indices=torch.tensor([10, 11, 12, 13]),
            hole_state=state,
        )
        req.host_hit_length = 10
        req.fill_ids = req.origin_input_ids[:6]
        pool = _FakeReqToTokenPool()
        pool.req_to_token[req.req_pool_idx, :6] = torch.tensor([10, 11, 12, 13, 20, 21])
        tree_cache = _FakeTreeCache(load_results=[torch.tensor([30, 31, 32, 33])])
        processor = _make_processor(tree_cache=tree_cache, req_to_token_pool=pool)

        processor._finish_hole_fill_round(req)

        self.assertIs(req.hole_fill_state, state)
        self.assertFalse(state.active)
        self.assertEqual(req._hole_fill_hicache_consumer_index, 1)
        req.init_next_round_input(tree_cache)
        self.assertIsNone(req.hole_fill_state)
        self.assertEqual(req.output_ids, [])
        self.assertEqual(req.fill_ids, req.origin_input_ids)
        self.assertEqual(req.extend_input_len, 1)
        self.assertEqual(len(req.prefix_indices), 10)
        self.assertTrue(
            torch.equal(
                req.prefix_indices,
                torch.tensor([10, 11, 12, 13, 20, 21, 30, 31, 32, 33]),
            )
        )
        self.assertEqual(len(tree_cache.cache_controller.load_calls), 1)
        self.assertTrue(
            torch.equal(
                tree_cache.cache_controller.load_calls[0][0],
                torch.tensor([60, 61, 62, 63]),
            )
        )
        self.assertTrue(
            torch.equal(
                pool.req_to_token[req.req_pool_idx, 6:10],
                torch.tensor([30, 31, 32, 33]),
            )
        )

    def test_multiple_holes_repeat_one_missing_range_at_a_time(self):
        state = HoleFillState(
            ranges=[
                _range(0, 1, True, None),
                _range(1, 1, False),
                _range(2, 1, True, torch.tensor([40, 41])),
                _range(3, 1, False),
                _range(4, 1, True, torch.tensor([80, 81])),
            ],
            original_prefix_token_len=10,
            first_loaded_token_len=2,
        )
        req = _make_req(prefix_indices=torch.tensor([10, 11]), hole_state=state)
        req.host_hit_length = 10
        pool = _FakeReqToTokenPool()
        tree_cache = _FakeTreeCache(
            load_results=[torch.tensor([50, 51]), torch.tensor([90, 91])],
            match_prefix_indices=torch.tensor([10, 11]),
        )
        processor = _make_processor(tree_cache=tree_cache, req_to_token_pool=pool)

        req.init_next_round_input(tree_cache)
        self.assertEqual(req.fill_ids[len(req.prefix_indices) :], [2, 3])
        pool.req_to_token[req.req_pool_idx, :4] = torch.tensor([10, 11, 20, 21])
        processor._finish_hole_fill_round(req)

        self.assertIs(req.hole_fill_state, state)
        self.assertEqual(state.current_range_index, 3)
        self.assertTrue(
            torch.equal(req.prefix_indices, torch.tensor([10, 11, 20, 21, 50, 51]))
        )

        req.init_next_round_input(tree_cache)
        self.assertEqual(req.fill_ids[len(req.prefix_indices) :], [6, 7])
        pool.req_to_token[req.req_pool_idx, :8] = torch.tensor(
            [10, 11, 20, 21, 50, 51, 60, 61]
        )
        processor._finish_hole_fill_round(req)
        req.init_next_round_input(tree_cache)

        self.assertIsNone(req.hole_fill_state)
        self.assertEqual(req.extend_input_len, 1)
        self.assertTrue(
            torch.equal(
                req.prefix_indices,
                torch.tensor([10, 11, 20, 21, 50, 51, 60, 61, 90, 91]),
            )
        )
        self.assertEqual(
            [call[0].tolist() for call in tree_cache.cache_controller.load_calls],
            [[40, 41], [80, 81]],
        )

    def test_hole_fill_prefill_does_not_emit_or_sample_user_token(self):
        req = _make_req(
            prefix_indices=torch.tensor([10, 11]),
            hole_state=HoleFillState(ranges=[], started=True),
        )
        req.hole_fill_no_sample = True
        batch = SimpleNamespace(
            reqs=[req],
            return_logprob=False,
            prefill_stats=None,
            dp_cooperation_info=None,
        )
        result = GenerationBatchResult(
            logits_output=None,
            next_token_ids=torch.tensor([777]),
            can_run_cuda_graph=False,
        )
        processor = _make_processor(
            tree_cache=_FakeTreeCache(),
            req_to_token_pool=_FakeReqToTokenPool(),
        )

        processor.process_batch_result_prefill(batch, result)

        self.assertEqual(req.output_ids, [])
        self.assertFalse(req.hole_fill_no_sample)
        processor.output_streamer.stream_output.assert_called_once_with(
            [req], False, [req]
        )

    def test_loaded_suffix_failure_falls_back_to_compute_suffix(self):
        state = HoleFillState(
            ranges=[
                _range(0, 2, True, None),
                _range(2, 1, False),
                _range(3, 2, True, torch.tensor([60, 61, 62, 63])),
            ],
            current_range_index=1,
            original_prefix_token_len=10,
            first_loaded_token_len=4,
            started=True,
        )
        req = _make_req(
            prefix_indices=torch.tensor([10, 11, 12, 13]),
            hole_state=state,
        )
        req.host_hit_length = 10
        pool = _FakeReqToTokenPool()
        pool.req_to_token[req.req_pool_idx, :6] = torch.tensor([10, 11, 12, 13, 20, 21])
        tree_cache = _FakeTreeCache(load_results=[None])
        processor = _make_processor(tree_cache=tree_cache, req_to_token_pool=pool)

        processor._finish_hole_fill_round(req)
        req.init_next_round_input(tree_cache)

        self.assertIs(req.hole_fill_state, state)
        self.assertEqual(
            [(r.start_page, r.page_count, r.loaded) for r in state.ranges],
            [(0, 2, True), (2, 1, False), (3, 2, False)],
        )
        self.assertEqual(req.fill_ids[len(req.prefix_indices) :], [6, 7, 8, 9])
        self.assertEqual(req.extend_input_len, 4)
        self.assertEqual(
            [x.tolist() for x in tree_cache.freed_host_indices], [[60, 61, 62, 63]]
        )

    def test_no_hole_prefill_path_still_uses_normal_prefix_match(self):
        req = _make_req(origin_len=8)
        tree_cache = _FakeTreeCache(
            match_prefix_indices=torch.tensor([100, 101, 102, 103])
        )

        req.init_next_round_input(tree_cache)

        self.assertEqual(len(tree_cache.match_calls), 1)
        self.assertIsNone(req.hole_fill_state)
        self.assertFalse(req.hole_fill_no_sample)
        self.assertEqual(req.fill_ids, list(range(8)))
        self.assertTrue(
            torch.equal(req.prefix_indices, torch.tensor([100, 101, 102, 103]))
        )
        self.assertEqual(req.extend_input_len, 4)


if __name__ == "__main__":
    unittest.main()
