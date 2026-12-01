import io
import json
from pathlib import Path
import unittest
import tempfile
import subprocess
import time
from unittest.mock import patch

from inkling_bench.core import percentile, run_cell, stream_request, summarize, validate
from inkling_bench.worker import command, probe_topology
from inkling_bench.prepare import count_template_tokens
from inkling_bench.resources import reduce_run
from inkling_bench.quality import score_prompts
from inkling_bench.steady import window_summary, run_steady


def fake_urlopen(request, timeout):
    body = json.loads(request.data)
    events = [
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"reasoning_content": "Think"}}]},
        {"choices": [{"delta": {"content": "answer"}}]},
        {"choices": [], "usage": {"prompt_tokens": 512, "completion_tokens": body["max_tokens"]}},
    ]
    if body["model"] == "broken":
        events = events[:-1]
    data = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    return io.BytesIO(data + b"data: [DONE]\n\n")


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.url = "http://test.invalid"
        self.mock = patch("urllib.request.urlopen", side_effect=fake_urlopen)
        self.mock.start()
        self.addCleanup(self.mock.stop)
        self.config = json.loads(Path("configs/smoke.json").read_text())
        self.prompt = {"sample_id": "test", "input_tokens": 512,
                       "messages": [{"role": "user", "content": "hello"}]}

    def test_context_guard(self):
        validate(self.config)
        self.config["max_model_len"] = 512
        with self.assertRaises(ValueError):
            validate(self.config)

    def test_template_mapping_and_list(self):
        self.assertEqual(count_template_tokens([1, 2, 3]), 3)
        self.assertEqual(count_template_tokens({"input_ids": [[1, 2, 3]], "attention_mask": [[1, 1, 1]]}), 3)

    def test_stream_reasoning_usage_and_timing(self):
        row = stream_request(self.url, self.config, self.prompt, 128)
        self.assertTrue(row["ok"], row)
        self.assertEqual(row["output_tokens"], 128)
        self.assertEqual(row["preview"], "Thinkanswer")
        self.assertEqual(len(row["stream_event_times_s"]), 2)
        self.assertLessEqual(row["ttft_s"], row["latency_s"])

    def test_missing_usage_is_failure(self):
        self.config["model"] = "broken"
        self.assertFalse(stream_request(self.url, self.config, self.prompt, 128)["ok"])

    def test_steady_window_counts_crossing_requests_only_inside_window(self):
        rows = [dict(ok=True, scheduled_at=90, finished_at=121, token_times_s=[5, 10, 11, 20, 30],
                     input_tokens=10, output_tokens=5, latency_s=31),
                dict(ok=True, scheduled_at=110, finished_at=122, token_times_s=[1, 9, 11],
                     input_tokens=10, output_tokens=3, latency_s=12),
                dict(ok=False, scheduled_at=105, finished_at=106, token_times_s=[.5])]
        result = window_summary(rows, 100, 120)
        self.assertEqual(result["emitted_output_tokens"], 5)
        self.assertEqual(result["output_tokens_per_s"], .25)
        self.assertEqual(result["latency_s_p50"], 12)
        self.assertEqual(result["failed_requests"], 1)

    def test_stream_token_accounting_counts_coalesced_chunks(self):
        config = dict(self.config, request_api="completions", record_token_times=True)
        prompt = dict(self.prompt, input_ids=[42] * 512)
        events = [{"choices": [{"text": "abc", "logprobs": {"token_logprobs": [-1, -1, -1]}}]},
                  {"choices": [], "usage": {"prompt_tokens": 512, "completion_tokens": 3}}]
        data = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + b"data: [DONE]\n\n"
        with patch("urllib.request.urlopen", return_value=io.BytesIO(data)):
            row = stream_request(self.url, config, prompt, 3)
        self.assertTrue(row["ok"], row)
        self.assertEqual(len(row["token_times_s"]), 3)
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            row = stream_request(self.url, config, prompt, 3)
        self.assertFalse(row["ok"])

    def test_continuous_clients_warm_measure_and_drain(self):
        config = dict(self.config, steady_warmup_s=.03, steady_max_warmup_s=1,
                      steady_window_s=.04, steady_windows=2)
        def response(*args):
            start = time.time()
            time.sleep(.005)
            return dict(ok=True, scheduled_at=start, finished_at=time.time(),
                        token_times_s=[.001], input_tokens=512, output_tokens=1, latency_s=.005)
        with patch("inkling_bench.steady.stream_request", side_effect=response):
            windows = run_steady(self.url, config, [self.prompt], 1, 2, io.StringIO())
        self.assertEqual(len(windows), 2)
        self.assertGreaterEqual(windows[0]["warmup_duration_s"], .03)
        self.assertGreater(windows[0]["emitted_output_tokens"], 0)
        self.assertGreaterEqual(windows[1]["drained_at"], windows[1]["finished_at"])

    def test_token_id_completions_stream(self):
        self.config["request_api"] = "completions"
        self.prompt["input_ids"] = [42] * 512
        def respond(request, timeout):
            body = json.loads(request.data)
            self.assertTrue(request.full_url.endswith("/v1/completions"))
            self.assertEqual(body["prompt"], self.prompt["input_ids"])
            self.assertNotIn("messages", body)
            events = [{"choices": [{"text": "answer"}]},
                      {"choices": [], "usage": {"prompt_tokens": 512, "completion_tokens": 128}}]
            return io.BytesIO(b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
                              + b"data: [DONE]\n\n")
        with patch("urllib.request.urlopen", side_effect=respond):
            row = stream_request(self.url, self.config, self.prompt, 128)
        self.assertTrue(row["ok"], row)
        self.assertEqual(row["preview"], "answer")

    def test_quality_probe_excludes_generated_token(self):
        prompt = dict(self.prompt, input_ids=[42] * 512)
        response = {"usage": {"prompt_tokens": 512}, "choices": [{"logprobs": {
            "token_logprobs": [None] + [-2.0] * 511 + [-100.0]}}]}
        with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(response).encode())):
            result = score_prompts(self.url, self.config, [prompt])
        self.assertEqual(result["mean_tail_nll"], 2.0)
        self.assertEqual(len(result["records"][0]["tail_logprobs"]), 256)

    def test_quality_probe_rejects_missing_prompt_scores(self):
        prompt = dict(self.prompt, input_ids=[42] * 512)
        response = {"usage": {"prompt_tokens": 512}, "choices": [{"logprobs": {
            "token_logprobs": [-2.0]}}]}
        with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(response).encode())):
            with self.assertRaises(ValueError):
                score_prompts(self.url, self.config, [prompt])

    def test_prompt_count_mismatch_is_failure(self):
        self.prompt["input_tokens"] = 511
        self.assertFalse(stream_request(self.url, self.config, self.prompt, 128)["ok"])

    def test_parallel_clients_record_all_requests(self):
        sink = io.StringIO()
        result = run_cell(self.url, self.config, [self.prompt], 128, 2, sink)
        self.assertEqual(result["successful_requests"], 8)
        self.assertEqual(len(sink.getvalue().splitlines()), 8)
        self.assertAlmostEqual(result["output_tokens_per_s"] * result["elapsed_s"], 1024)

    def test_failed_tokens_excluded(self):
        result = summarize([{"ok": False, "output_tokens": 100}], 2)
        self.assertEqual(result["output_tokens_per_s"], 0)
        self.assertIsNone(result["ttft_s_p99"])

    def test_percentile(self):
        self.assertEqual(percentile([1, 2, 3, 4], .5), 2.5)

    def test_speculator_explicit(self):
        baseline = command(self.config, {"model_path": "/model"})
        self.assertNotIn("--speculative-config", baseline)
        self.assertIn("--no-enable-prefix-caching", baseline)
        self.config["speculative_tokens"] = 7
        self.assertIn("--speculative-config", command(self.config, {"model_path": "/model"}))

    def test_fp8_cache_forwarded_to_both_backends(self):
        for engine in ("vllm", "sglang"):
            config = dict(self.config, engine=engine, kv_cache_dtype="fp8_e4m3")
            cmd = command(config, {"model_path": "/model"})
            self.assertEqual(cmd[cmd.index("--kv-cache-dtype") + 1], "fp8_e4m3")

    def test_two_gpu_strategies(self):
        self.config.update(gpu_count=2)
        cmd = command(self.config, {"model_path": "/model"})
        self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "2")
        self.assertIn("--enable-expert-parallel", cmd)
        self.config["strategy"] = "replicas"
        cmd = command(self.config, {"model_path": "/model"}, port=8001)
        self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "1")
        self.assertNotIn("--enable-expert-parallel", cmd)
        self.assertEqual(cmd[cmd.index("--port") + 1], "8001")

    def test_unsupported_topology_is_not_fatal(self):
        with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 255, "unsupported", "")):
            self.assertEqual(probe_topology()["returncode"], 255)
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 15)):
            self.assertIn("error", probe_topology())

    def test_replica_routing(self):
        with patch("urllib.request.urlopen", side_effect=fake_urlopen) as client:
            result = run_cell(["http://first.invalid", "http://second.invalid"], self.config,
                              [self.prompt], 128, 2, io.StringIO())
        urls = [call.args[0].full_url for call in client.call_args_list]
        self.assertEqual(sum("first.invalid" in url for url in urls), 4)
        self.assertEqual(sum("second.invalid" in url for url in urls), 4)
        self.assertEqual(result["successful_requests"], 8)

    def test_resource_reduction_uses_measurement_window(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "cell.summary.json").write_text(json.dumps({"started_at": 10, "finished_at": 20}))
            samples = [{"timestamp": t, "gpu_csv": f"uuid,H100,80000,{memory},90,300,50",
                        "process_tree_pss_bytes": 2**30,
                        "engine_metrics": 'vllm:spec_decode_num_draft_tokens_total{model="x"} 100\n'}
                       for t, memory in [(5, 70000), (15, 40000), (25, 60000)]]
            (root / "telemetry.jsonl").write_text("\n".join(json.dumps(s) for s in samples) + '\n{"partial":')
            result = reduce_run(root)
        self.assertEqual(result["resources"]["cell.summary.json"]["peak_gpu_memory_mib"], 40000)
        self.assertEqual(result["resources"]["overall"]["peak_gpu_memory_mib"], 70000)
        self.assertEqual(result["resources"]["cell.summary.json"]["peak_process_tree_pss_gib"], 1)
        self.assertEqual(result["malformed_telemetry_lines"], 1)
        self.assertEqual(result["last_engine_counters_including_warmup"]["vllm:spec_decode_num_draft_tokens_total"], 100)


if __name__ == "__main__":
    unittest.main()
