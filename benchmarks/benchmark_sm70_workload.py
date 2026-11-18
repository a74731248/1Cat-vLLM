# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Workload-level benchmark for the SM70 TP4 long-context route.

``benchmarks.benchmark_sm70_decode`` measures a single request with a fixed
prompt. That is enough to compare engine knobs, but it cannot answer the
questions raised by the TP4 optimization plan:

* does async scheduling still win when several requests are in flight?
* does the win survive a different prompt length?
* how much does a warm prefix cache actually save on a long context?

This tool measures serving behaviour instead of a single request:

* concurrency: requests are submitted in waves of ``--concurrency`` so the
  engine always has a known number of requests in flight;
* prefix-cache-aware workloads: ``cold``, ``repeat``, ``shared_prefix`` and
  ``multi_turn`` map to the four workload shapes listed in the plan;
* prompt length sweep: ``--input-lens`` cycles the context size per round;
* resource accounting: KV cache capacity and peak GPU memory are recorded so
  a throughput win cannot be bought with capacity.

Every workload shape and prompt length is measured inside one engine start,
because loading the checkpoint dominates the wall-clock cost of a sweep.

Every request uses a fixed sampling seed and its output token hash is
recorded, so a configuration change can be gated on identical outputs.
"""

import argparse
import json
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from benchmarks.benchmark_sm70_decode import (
    _hash_ids,
    _json_safe,
    _make_prompt_token_ids,
    _parse_extra_engine_args,
    _request_metrics_dict,
    _tracked_env,
)

WORKLOADS = ("cold", "repeat", "shared_prefix", "multi_turn", "mixed")


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {}
    return {
        "mean": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


class _GpuMemorySampler:
    """Track peak ``memory.used`` per GPU while the workload runs."""

    def __init__(self, interval: float = 0.25) -> None:
        self.interval = interval
        self.peak_mib: dict[str, int] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample_once(self) -> None:
        try:
            output = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except Exception:
            return
        for line in output.stdout.splitlines():
            index, _, used = line.partition(",")
            index = index.strip()
            try:
                used_mib = int(used.strip())
            except ValueError:
                continue
            previous = self.peak_mib.get(index, 0)
            if used_mib > previous:
                self.peak_mib[index] = used_mib

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


def _prefix_cache_counters(llm: Any) -> dict[str, int]:
    """Read the engine's prefix-cache counters (Prometheus snapshot)."""
    counters = {"queries": 0, "hits": 0}
    try:
        metrics = llm.get_metrics()
    except Exception:
        return counters
    for metric in metrics:
        name = getattr(metric, "name", "")
        value = getattr(metric, "value", None)
        if value is None:
            continue
        if name == "vllm:prefix_cache_queries":
            counters["queries"] += int(value)
        elif name == "vllm:prefix_cache_hits":
            counters["hits"] += int(value)
    return counters


def _kv_cache_capacity(llm: Any) -> dict[str, Any]:
    """Report KV cache capacity so throughput wins cannot hide a capacity loss."""
    try:
        cache_config = llm.llm_engine.vllm_config.cache_config
        num_blocks = int(cache_config.num_gpu_blocks or 0)
        block_size = int(cache_config.block_size or 0)
    except Exception:
        return {}
    return {
        "num_gpu_blocks": num_blocks,
        "block_size": block_size,
        "kv_cache_tokens": num_blocks * block_size,
    }


def _unique_token_ids(tokenizer: Any, request_index: int, length: int) -> list[int]:
    """Deterministic per-request token ids that differ between requests."""
    if length <= 0:
        return []
    try:
        vocab_size = len(tokenizer)
    except TypeError:
        vocab_size = 32000
    marker = tokenizer.encode(
        f" unique request marker {request_index} ", add_special_tokens=False
    )
    if not marker:
        marker = [request_index + 1]
    ids: list[int] = []
    while len(ids) < length:
        for token_id in marker:
            if len(ids) >= length:
                break
            shifted = (token_id + request_index * 17 + len(ids)) % max(vocab_size, 1)
            ids.append(shifted)
    return ids


def _build_prompts(
    tokenizer: Any,
    args: argparse.Namespace,
    workload: str,
    input_len: int,
) -> list[dict[str, Any]]:
    """Build the prompt list for one workload shape at one context length."""
    base_ids = _make_prompt_token_ids(
        tokenizer,
        args.prompt_base,
        args.prompt_suffix,
        input_len,
    )

    if workload == "repeat":
        return [
            {"name": f"repeat_{index}", "token_ids": list(base_ids)}
            for index in range(args.num_requests)
        ]

    if workload == "shared_prefix":
        prefix_len = args.shared_prefix_len or input_len // 2
        if not 0 < prefix_len < input_len:
            raise ValueError(
                "--shared-prefix-len must be inside (0, input len); got "
                f"{prefix_len} with input len {input_len}"
            )
        tail_len = args.unique_tail_len or (input_len - prefix_len)
        prompts = []
        for index in range(args.num_requests):
            tail = _unique_token_ids(tokenizer, index, tail_len)
            prompts.append(
                {
                    "name": f"shared_prefix_{index}",
                    "token_ids": list(base_ids[:prefix_len]) + tail,
                }
            )
        return prompts

    if workload == "multi_turn":
        # Each round appends the previous round's generated tokens to the
        # conversation, so the prefix cache can reuse the earlier context.
        return [
            {
                "name": f"multi_turn_{index}",
                "token_ids": list(base_ids),
                "append_previous_output": True,
            }
            for index in range(args.num_requests)
        ]

    if workload == "cold":
        # Every request keeps the same length but starts with a unique head, so
        # no request shares a reusable prefix with another one and the prefix
        # cache cannot produce a hit.
        head_len = args.unique_tail_len or 16
        if head_len >= input_len:
            raise ValueError(
                "--unique-tail-len must be smaller than the context length"
            )
        return [
            {
                "name": f"cold_{index}",
                "token_ids": _unique_token_ids(tokenizer, index, head_len)
                + list(base_ids[head_len:]),
            }
            for index in range(args.num_requests)
        ]

    # mixed: half the requests share a prefix, half are unique.
    prompts = []
    prefix_len = args.shared_prefix_len or input_len // 2
    tail_len = args.unique_tail_len or 16
    for index in range(args.num_requests):
        if index % 2 == 0:
            tail = _unique_token_ids(tokenizer, index, input_len - prefix_len)
            prompts.append(
                {
                    "name": f"mixed_shared_{index}",
                    "token_ids": list(base_ids[:prefix_len]) + tail,
                }
            )
        else:
            prompts.append(
                {
                    "name": f"mixed_unique_{index}",
                    "token_ids": _unique_token_ids(tokenizer, index, tail_len)
                    + list(base_ids[tail_len:]),
                }
            )
    return prompts


def _run_wave(
    llm: Any,
    prompts: list[dict[str, Any]],
    sampling_params: Any,
    *,
    reset_prefix_cache: bool,
) -> tuple[float, list[dict[str, Any]]]:
    """Submit one wave of prompts and collect per-request metrics."""
    if reset_prefix_cache and not llm.reset_prefix_cache():
        raise RuntimeError("Failed to reset the prefix cache before the wave.")

    request_prompts = [
        {"prompt_token_ids": list(prompt["token_ids"])} for prompt in prompts
    ]
    start = time.perf_counter()
    outputs = llm.generate(request_prompts, sampling_params, use_tqdm=False)
    elapsed = time.perf_counter() - start

    results: list[dict[str, Any]] = []
    for prompt, output in zip(prompts, outputs):
        token_ids = list(output.outputs[0].token_ids)
        results.append(
            {
                "name": prompt["name"],
                "input_tokens": len(prompt["token_ids"]),
                "output_tokens": len(token_ids),
                "token_hash": _hash_ids(token_ids),
                "token_ids": token_ids,
                "finish_reason": output.outputs[0].finish_reason,
                "request_metrics": _request_metrics_dict(
                    output.metrics, len(token_ids)
                ),
            }
        )
    return elapsed, results


def _collect(values: list[dict[str, Any] | None], key: str) -> list[float]:
    collected = []
    for item in values:
        if not item:
            continue
        value = item.get(key)
        if value is not None:
            collected.append(float(value))
    return collected


def _round_summary(elapsed: float, results: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [item["request_metrics"] for item in results]
    output_tokens = sum(item["output_tokens"] for item in results)
    return {
        "elapsed_seconds": elapsed,
        "requests": len(results),
        "output_tokens": output_tokens,
        "throughput_tps": output_tokens / elapsed if elapsed > 0 else None,
        "first_token_latency": _summary(_collect(metrics, "first_token_latency")),
        "tpot_seconds": _summary(_collect(metrics, "tpot_seconds")),
        "prefill_time": _summary(_collect(metrics, "prefill_time")),
        "queued_time": _summary(_collect(metrics, "queued_time")),
        "decode_time": _summary(_collect(metrics, "decode_time")),
    }


def _aggregate(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    all_requests = [
        request for round_data in rounds for request in round_data["requests"]
    ]
    all_metrics = [request["request_metrics"] for request in all_requests]
    total_output_tokens = sum(request["output_tokens"] for request in all_requests)
    total_elapsed = sum(round_data["elapsed_seconds"] for round_data in rounds)
    return {
        "rounds": len(rounds),
        "requests": len(all_requests),
        "output_tokens": total_output_tokens,
        "elapsed_seconds": total_elapsed,
        "throughput_tps": (
            total_output_tokens / total_elapsed if total_elapsed > 0 else None
        ),
        "first_token_latency": _summary(_collect(all_metrics, "first_token_latency")),
        "tpot_seconds": _summary(_collect(all_metrics, "tpot_seconds")),
        "prefill_time": _summary(_collect(all_metrics, "prefill_time")),
        "queued_time": _summary(_collect(all_metrics, "queued_time")),
    }


def _parse_int_list(raw: str) -> list[int]:
    values = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        values.append(int(part))
    if not values:
        raise ValueError("Expected a comma-separated list of positive integers")
    return values


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--workloads",
        default="cold",
        help=(
            "Comma-separated workload shapes: cold, repeat, shared_prefix, "
            "multi_turn, mixed. All shapes run inside one engine start."
        ),
    )
    parser.add_argument(
        "--input-lens",
        default="",
        help=(
            "Comma-separated context lengths cycled per round. Empty means "
            "use --input-len for every round."
        ),
    )
    parser.add_argument("--num-requests", type=int, default=4)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of requests submitted per wave (requests in flight).",
    )
    parser.add_argument(
        "--concurrencies",
        default="",
        help=(
            "Comma-separated concurrency levels cycled per workload. Empty "
            "means use --concurrency for every workload."
        ),
    )
    parser.add_argument("--input-len", type=int, default=65536)
    parser.add_argument("--output-len", type=int, default=64)
    parser.add_argument(
        "--shared-prefix-len",
        type=int,
        default=0,
        help="Shared prefix length for the shared_prefix workload (0 = half).",
    )
    parser.add_argument(
        "--unique-tail-len",
        type=int,
        default=0,
        help="Unique tail length per request (0 = derived from --input-len).",
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument(
        "--warmup-all-shapes",
        action="store_true",
        help=(
            "Warm every (concurrency, input length) combination before the "
            "measured rounds, not just the first one. The engine only "
            "compiles a Triton specialization once it has seen the matching "
            "MoE token scale, so a deployment that only warms one shape can "
            "still trigger an inference-time JIT compile (and, on SM70, an "
            "engine crash) on the first request of an unseen shape."
        ),
    )
    parser.add_argument(
        "--reset-prefix-cache-between-rounds",
        action="store_true",
        help="Reset the prefix cache before every measured round.",
    )
    parser.add_argument(
        "--reset-prefix-cache-before-wave",
        action="store_true",
        help="Reset the prefix cache before every wave (cold-start behavior).",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--quantization")
    parser.add_argument("--kv-cache-dtype")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int)
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--disable-custom-all-reduce", action="store_true")
    parser.add_argument("--disable-log-stats", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attention-backend")
    parser.add_argument(
        "--prompt-base",
        default=(
            "This fixed benchmark prompt is used to create a deterministic "
            "tokenized input for workload measurement. "
        ),
    )
    parser.add_argument("--prompt-suffix", default="")
    parser.add_argument("--engine-arg", action="append", default=[])
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.num_requests <= 0:
        raise ValueError("--num-requests must be positive")
    if args.concurrency <= 0:
        raise ValueError("--concurrency must be positive")
    if args.repeat <= 0:
        raise ValueError("--repeat must be positive")
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")

    workloads = [item.strip() for item in args.workloads.split(",") if item.strip()]
    for workload in workloads:
        if workload not in WORKLOADS:
            raise ValueError(f"Unknown workload {workload!r}; expected {WORKLOADS}")
    input_lens = (
        _parse_int_list(args.input_lens) if args.input_lens else [args.input_len]
    )
    concurrencies = (
        _parse_int_list(args.concurrencies)
        if args.concurrencies
        else [args.concurrency]
    )
    if any(value <= 0 for value in concurrencies):
        raise ValueError("Every concurrency level must be positive")

    from transformers import AutoTokenizer

    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model),
        trust_remote_code=args.trust_remote_code,
    )
    sampling_params = SamplingParams(
        max_tokens=args.output_len,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        presence_penalty=args.presence_penalty,
        ignore_eos=args.ignore_eos,
        skip_special_tokens=False,
        seed=args.seed,
    )

    engine_kwargs: dict[str, Any] = {
        "model": str(args.model),
        "trust_remote_code": args.trust_remote_code,
        "tensor_parallel_size": args.tensor_parallel_size,
        "dtype": args.dtype,
        "quantization": args.quantization,
        "kv_cache_dtype": args.kv_cache_dtype,
        "max_model_len": args.max_model_len,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "max_num_seqs": args.max_num_seqs,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enforce_eager": args.enforce_eager,
        "disable_custom_all_reduce": args.disable_custom_all_reduce,
        "disable_log_stats": args.disable_log_stats,
        "seed": args.seed,
        "attention_backend": args.attention_backend,
    }
    engine_kwargs.update(_parse_extra_engine_args(args.engine_arg))
    engine_kwargs = {
        key: value for key, value in engine_kwargs.items() if value is not None
    }

    load_start = time.perf_counter()
    llm = LLM(**engine_kwargs)
    load_seconds = time.perf_counter() - load_start

    sampler = _GpuMemorySampler()
    sampler.start()
    counters_before = _prefix_cache_counters(llm)

    workload_results: list[dict[str, Any]] = []
    try:
        if args.warmup:
            if args.warmup_all_shapes:
                # Cover every target (concurrency, prompt length) shape so the
                # engine compiles the matching Triton specializations during
                # warmup instead of on the first inference-time request.
                # The cold prompt shape is used on purpose: it shares no
                # reusable prefix, so the warmup cannot be mistaken for a
                # cache hit once the cache is reset.
                for warmup_len in input_lens:
                    for warmup_concurrency in concurrencies:
                        warmup_prompts = _build_prompts(
                            tokenizer, args, "cold", warmup_len
                        )
                        for _ in range(args.warmup):
                            print(
                                f"[sm70-workload] warmup "
                                f"request_len={warmup_len} "
                                f"concurrency={warmup_concurrency}",
                                flush=True,
                            )
                            _run_wave(
                                llm,
                                warmup_prompts[:warmup_concurrency],
                                sampling_params,
                                reset_prefix_cache=False,
                            )
            else:
                # Warm the engine on the first workload shape, then clear the
                # prefix cache so the warmup cannot be mistaken for a cache hit.
                warmup_prompts = _build_prompts(
                    tokenizer, args, workloads[0], input_lens[0]
                )
                for _ in range(args.warmup):
                    print(
                        f"[sm70-workload] warmup request_len={input_lens[0]}",
                        flush=True,
                    )
                    _run_wave(
                        llm,
                        warmup_prompts[: args.concurrency],
                        sampling_params,
                        reset_prefix_cache=False,
                    )
            llm.reset_prefix_cache()

        for workload in workloads:
            for concurrency in concurrencies:
                rounds: list[dict[str, Any]] = []
                conversation: list[int] | None = None
                for round_index in range(args.repeat):
                    input_len = input_lens[round_index % len(input_lens)]
                    print(
                        f"[sm70-workload] start workload={workload} "
                        f"concurrency={concurrency} round={round_index} "
                        f"input_len={input_len}",
                        flush=True,
                    )
                    if (
                        args.reset_prefix_cache_between_rounds
                        and not llm.reset_prefix_cache()
                    ):
                        raise RuntimeError(
                            "Failed to reset the prefix cache before the round."
                        )

                    prompts = _build_prompts(tokenizer, args, workload, input_len)
                    round_prompts = []
                    for prompt in prompts:
                        token_ids = list(prompt["token_ids"])
                        if prompt.get("append_previous_output") and conversation:
                            token_ids = (token_ids + conversation)[-input_len:]
                        round_prompts.append({**prompt, "token_ids": token_ids})

                    results: list[dict[str, Any]] = []
                    waves: list[dict[str, Any]] = []
                    wave_elapsed = 0.0
                    for wave_index, start_index in enumerate(
                        range(0, len(round_prompts), concurrency)
                    ):
                        wave = round_prompts[start_index : start_index + concurrency]
                        elapsed, wave_results = _run_wave(
                            llm,
                            wave,
                            sampling_params,
                            reset_prefix_cache=args.reset_prefix_cache_before_wave,
                        )
                        wave_elapsed += elapsed
                        results.extend(wave_results)
                        waves.append(
                            {
                                "wave": wave_index,
                                "wave_size": len(wave),
                                "elapsed_seconds": elapsed,
                            }
                        )
                        print(
                            f"[sm70-workload] wave workload={workload} "
                            f"concurrency={concurrency} round={round_index} "
                            f"input_len={input_len} "
                            f"wave_size={len(wave)} elapsed={elapsed:.3f}s",
                            flush=True,
                        )
                        if workload == "multi_turn" and wave_results:
                            conversation = list(wave_results[-1]["token_ids"])

                    rounds.append(
                        {
                            "round": round_index,
                            "input_len": input_len,
                            "elapsed_seconds": wave_elapsed,
                            "waves": waves,
                            "summary": _round_summary(wave_elapsed, results),
                            "requests": results,
                        }
                    )

                workload_results.append(
                    {
                        "workload": workload,
                        "concurrency": concurrency,
                        "input_lens": input_lens,
                        "rounds": rounds,
                        "summary": _aggregate(rounds),
                    }
                )
    finally:
        sampler.stop()

    counters_after = _prefix_cache_counters(llm)
    prefix_queries = counters_after["queries"] - counters_before["queries"]
    prefix_hits = counters_after["hits"] - counters_before["hits"]

    payload = {
        "model": str(args.model),
        "env": _tracked_env(),
        "engine_kwargs": engine_kwargs,
        "workload": {
            "workloads": workloads,
            "num_requests": args.num_requests,
            "concurrency": args.concurrency,
            "concurrencies": concurrencies,
            "input_lens": input_lens,
            "output_len": args.output_len,
            "shared_prefix_len": args.shared_prefix_len,
            "unique_tail_len": args.unique_tail_len,
            "repeat": args.repeat,
            "warmup": args.warmup,
            "warmup_all_shapes": args.warmup_all_shapes,
            "reset_prefix_cache_between_rounds": args.reset_prefix_cache_between_rounds,
            "reset_prefix_cache_before_wave": args.reset_prefix_cache_before_wave,
            "seed": args.seed,
        },
        "load_seconds": load_seconds,
        "resource": {
            **_kv_cache_capacity(llm),
            "peak_gpu_memory_used_mib": sampler.peak_mib,
        },
        "prefix_cache": {
            "queries": prefix_queries,
            "hits": prefix_hits,
            "hit_rate": prefix_hits / prefix_queries if prefix_queries else None,
        },
        "workloads": workload_results,
    }

    payload = _json_safe(payload)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    printable = {
        "prefix_cache": payload["prefix_cache"],
        "resource": payload["resource"],
        "workloads": [
            {
                "workload": item["workload"],
                "concurrency": item["concurrency"],
                "summary": item["summary"],
            }
            for item in payload["workloads"]
        ],
    }
    print(json.dumps(printable, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
