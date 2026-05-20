"""End-to-end HiCache storage hole-fill validation."""

import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager

import requests

from sglang.benchmark.utils import get_tokenizer
from sglang.srt.mem_cache.utils import get_hash_str
from sglang.srt.observability.forward_pass_metrics import decode as decode_fpm
from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=240, suite="base-b-test-1-gpu-small")


class _ForwardPassMetricSubscriber:
    def __init__(self, endpoint: str):
        import zmq

        self._zmq = zmq
        self._ctx = zmq.Context()
        self._socket = self._ctx.socket(zmq.SUB)
        self._socket.setsockopt(zmq.SUBSCRIBE, b"")
        self._socket.setsockopt(zmq.RCVTIMEO, 100)
        self._socket.connect(endpoint)

    def close(self):
        self._socket.close(linger=0)
        self._ctx.term()

    def drain(self):
        while True:
            try:
                self._socket.recv_multipart(flags=self._zmq.NOBLOCK)
            except self._zmq.Again:
                return

    @contextmanager
    def collect(self):
        metrics = []
        stop = threading.Event()

        def recv_loop():
            while not stop.is_set():
                try:
                    _topic, _seq, payload = self._socket.recv_multipart()
                    metrics.append(decode_fpm(payload))
                except self._zmq.Again:
                    pass

        self.drain()
        thread = threading.Thread(target=recv_loop, daemon=True)
        thread.start()
        try:
            yield metrics
        finally:
            time.sleep(0.5)
            stop.set()
            thread.join(timeout=2)


class TestHiCacheStorageHoles(CustomTestCase):
    model = "Qwen/Qwen3-0.6B"
    served_model_name = "hicache-hole-phase5"
    page_size = 1

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp()
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.fpm_endpoint_base = f"ipc://{cls.temp_dir}/fpm"
        cls.fpm_endpoint = f"{cls.fpm_endpoint_base}.0"
        cls.tokenizer = get_tokenizer(cls.model)

        extra_config = {"prefetch_threshold": cls.page_size}
        env = {
            "SGLANG_ENABLE_DETERMINISTIC_INFERENCE": "1",
            "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR": cls.temp_dir,
            "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "0",
        }
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--served-model-name",
                cls.served_model_name,
                "--enable-hierarchical-cache",
                "--hicache-storage-backend",
                "file",
                "--hicache-storage-prefetch-policy",
                "wait_complete",
                "--hicache-storage-backend-extra-config",
                json.dumps(extra_config),
                "--hicache-write-policy",
                "write_through",
                "--hicache-ratio",
                "1.2",
                "--hicache-io-backend",
                "direct",
                "--hicache-mem-layout",
                "page_first_direct",
                "--page-size",
                str(cls.page_size),
                "--max-total-tokens",
                "2048",
                "--sampling-defaults",
                "openai",
                "--enable-forward-pass-metrics",
                "--forward-pass-metrics-ipc-name",
                cls.fpm_endpoint_base,
            ],
            env=env,
        )
        cls.fpm = _ForwardPassMetricSubscriber(cls.fpm_endpoint)
        time.sleep(0.5)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "fpm") and cls.fpm:
            cls.fpm.close()
        if hasattr(cls, "process") and cls.process:
            kill_process_tree(cls.process.pid)
        if hasattr(cls, "temp_dir"):
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def _send_generate(
        self, input_ids, max_new_tokens=3, return_logprob=False, logprob_start_len=-1
    ):
        response = requests.post(
            f"{self.base_url}/generate",
            json={
                "input_ids": input_ids,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": max_new_tokens,
                    "ignore_eos": True,
                    "sampling_seed": 0,
                },
                "return_logprob": return_logprob,
                "logprob_start_len": logprob_start_len if return_logprob else -1,
            },
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def _flush_cache(self, timeout=60):
        response = requests.post(
            f"{self.base_url}/flush_cache",
            params={"timeout": timeout},
            timeout=timeout + 10,
        )
        self.assertEqual(response.status_code, 200, response.text)

    def _clear_storage(self):
        response = requests.post(
            f"{self.base_url}/hicache/storage-backend/clear",
            timeout=30,
        )
        self.assertEqual(response.status_code, 200, response.text)

    def _reset_cache_and_storage(self):
        self._flush_cache()
        self._clear_storage()
        self.fpm.drain()

    def _prompt_ids(self, text: str, length: int):
        token_ids = self.tokenizer.encode(text)
        self.assertGreaterEqual(len(token_ids), length)
        return token_ids[:length]

    def _prefix_hashes(self, input_ids):
        hashes = []
        last_hash = None
        for token_id in input_ids[:-1]:
            last_hash = get_hash_str([token_id], last_hash)
            hashes.append(last_hash)
        return hashes

    def _storage_path(self, hash_value: str):
        return os.path.join(
            self.temp_dir, f"{hash_value}_{self.served_model_name}_0_1.bin"
        )

    def _wait_for_storage_pages(self, input_ids, timeout=30):
        paths = [
            self._storage_path(hash_value)
            for hash_value in self._prefix_hashes(input_ids)
        ]
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if all(os.path.exists(path) for path in paths):
                return paths
            time.sleep(0.2)
        missing = [path for path in paths if not os.path.exists(path)]
        self.fail(f"Timed out waiting for HiCache storage pages: {missing}")

    def _seed_storage(self, input_ids):
        self._send_generate(input_ids, max_new_tokens=1)
        self._flush_cache()
        return self._wait_for_storage_pages(input_ids)

    def _delete_prefix_pages(self, input_ids, page_indices):
        hashes = self._prefix_hashes(input_ids)
        for page_index in page_indices:
            os.remove(self._storage_path(hashes[page_index]))

    def _collect_replay(
        self,
        input_ids,
        max_new_tokens=3,
        expected_prefill_count=1,
        return_logprob=False,
        logprob_start_len=-1,
    ):
        with self.fpm.collect() as metrics:
            response = self._send_generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                return_logprob=return_logprob,
                logprob_start_len=logprob_start_len,
            )
            deadline = time.monotonic() + 5
            while (
                len(self._prefill_input_tokens(metrics)) < expected_prefill_count
                and time.monotonic() < deadline
            ):
                time.sleep(0.1)
        return response, metrics

    def _prefill_metrics(self, metrics):
        return [
            metric
            for metric in metrics
            if metric.scheduled_requests.num_prefill_requests > 0
        ]

    def _prefill_input_tokens(self, metrics):
        return [
            metric.scheduled_requests.sum_prefill_tokens
            for metric in self._prefill_metrics(metrics)
        ]

    def _prefill_kv_tokens(self, metrics):
        return [
            metric.scheduled_requests.sum_prefill_kv_tokens
            for metric in self._prefill_metrics(metrics)
        ]

    def _assert_prefill_inputs(self, metrics, expected_tokens, matched_prefix_len):
        self.assertEqual(self._prefill_input_tokens(metrics), expected_tokens)
        self.assertGreaterEqual(
            self._prefill_kv_tokens(metrics)[-1], matched_prefix_len
        )

    def test_single_hole_loads_suffix_and_matches_full_recompute(self):
        self._reset_cache_and_storage()
        input_ids = self.tokenizer.encode(
            "Question: What is the capital city of France? Answer: Paris. "
            "Question: What is the capital city of Germany? Answer:"
        )
        self.assertGreaterEqual(len(input_ids), 12)
        self._seed_storage(input_ids)
        self._delete_prefix_pages(input_ids, [2])
        matched_prefix_len = len(input_ids) - 1

        replay, metrics = self._collect_replay(
            input_ids,
            max_new_tokens=1,
            expected_prefill_count=2,
        )

        self._assert_prefill_inputs(metrics, [1, 1], matched_prefix_len)

        self.assertEqual(replay["meta_info"]["prompt_tokens"], len(input_ids))

    def test_two_holes_run_two_internal_extends_before_generation(self):
        self._reset_cache_and_storage()
        input_ids = self._prompt_ids(
            "Another deterministic prompt checks repeated hole filling across separated cache pages.",
            10,
        )
        self._seed_storage(input_ids)
        self._delete_prefix_pages(input_ids, [1, 3])

        _, metrics = self._collect_replay(
            input_ids, max_new_tokens=2, expected_prefill_count=3
        )

        matched_prefix_len = len(input_ids) - 1
        self._assert_prefill_inputs(metrics, [1, 1, 1], matched_prefix_len)


if __name__ == "__main__":
    unittest.main()
