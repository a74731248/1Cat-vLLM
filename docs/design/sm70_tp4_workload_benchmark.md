# SM70 TP4 Workload Benchmark, Prefix Cache Semantics, and JIT Stability

This ledger records the workload-level test work for the Qwen3.6-35B-A3B-AWQ
TP4 long-context route on four V100-SXM2 GPUs. It covers the new workload
benchmark tool, the prefix-cache hit-length semantics that the tool exposed,
the difference between the production and in-process prefix-cache defaults,
and a stability failure found while running the tool.

The route is TP4 with CUDA graphs (`capture_sizes=[1,2,4,8]`), FP8 E5M2 KV
cache, and the `FLASH_ATTN_V100` attention backend. Measurements come from
4x V100-SXM2-16GB with NVLink NV2.

## Workload Benchmark Tool

`benchmarks/benchmark_sm70_workload.py` drives the in-process `LLM` API and
reports end-to-end metrics instead of profiler kernel time. It supports:

- concurrency waves (`--concurrency`, `--concurrencies`) so several requests
  are in flight together;
- prompt-length sweeps (`--input-len`, `--input-lens`);
- four workload shapes (`--workloads`): `cold`, `repeat`, `shared_prefix`,
  `multi_turn`, `mixed`;
- per-request TTFT, TPOT, prefill time, queue time, plus the output token
  hash used as an output-consistency gate;
- per-wave timings, so the first wave of a (concurrency, prompt length) cell
  can be separated from the steady state that follows it;
- `--warmup-all-shapes`, which warms every (concurrency, prompt length)
  combination before the measured rounds instead of only the first one;
- KV cache capacity and peak GPU memory sampling (an `nvidia-smi` sampler
  thread runs alongside the benchmark);
- prefix-cache counters (`vllm:prefix_cache_queries` / `vllm:prefix_cache_hits`).

For `cold` and `mixed`, the per-request unique tokens are placed at the
**head** of the prompt. Placing them at the tail leaves a long shared prefix
and the requests still hit the prefix cache, which breaks the cold control.

Example (TP4, 4 concurrent requests, 64K input, chunk 16384):

```bash
cd /home/joe
export PYTHONPATH=/home/joe/workspace/1Cat-vLLM
export CUDA_VISIBLE_DEVICES=0,1,2,3
export VLLM_HOST_IP=127.0.0.1

/home/joe/workspace/1Cat-vLLM/.venv-sm70/bin/python -m benchmarks.benchmark_sm70_workload \
  --model /home/joe/workspace/models/tclf90/Qwen3.6-35B-A3B-AWQ \
  --attention-backend FLASH_ATTN_V100 \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.88 \
  --max-model-len 262144 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 16384 \
  --input-len 65536 \
  --num-requests 4 \
  --concurrency 4 \
  --workloads cold,repeat,shared_prefix,multi_turn \
  --output-len 64 \
  --seed 20260620 \
  --trust-remote-code \
  --kv-cache-dtype fp8_e5m2 \
  --out /tmp/workload_prefixcache.json \
  --engine-arg enable_prefix_caching=True
```

## Prefix Cache Hit Length Is Bounded by the Scheduler Step Boundary

The model is hybrid (30 linear-attention + 10 full-attention layers). On this
route, enabling prefix caching forces `mamba_cache_mode="align"`
(`vllm/model_executor/models/config.py:356`, log line `Prefix caching is
enabled with Mamba cache 'align' mode.` from
`vllm/model_executor/models/config.py:389`).

`MambaManager.find_longest_cache_hit()` only searches `[0, max_num_blocks-1]`
with `max_num_blocks = (num_tokens - 1) // block_size`, and in `align` mode the
mamba state is only stored at scheduler step boundaries. The last block must be
recomputed, so a prompt that fits in a single scheduler step has **zero**
reusable state, while a prompt spanning `N` steps can reuse `N - 1` steps.

Measured with the `tests/v1/core/test_prefix_caching.py` fixtures (block size
16):

| `mamba_cache_mode` | 1024 tok | 2048 | 4096 | 8192 | 65536 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `all` | 1008 | 2032 | 4080 | 8176 | 65520 |
| `align` | **0** | **0** | **0** | 4096 | 61440 |

With `max_num_batched_tokens=16384`, a 64K prompt spans four scheduler steps
and can reuse 49,152 tokens (75%). This is why a cold 64K benchmark shows no
cache benefit while repeated or shared-prefix workloads gain a lot:

| workload (4 concurrent, 64K input) | cache off | cache on (steady state) |
| --- | ---: | ---: |
| `cold` | 36.8 s | 2.1 s |
| `repeat` | 36.9 s | 2.0 s |
| `shared_prefix` | 32.3 s | 1.5 s |
| `multi_turn` | 37.0 s | 2.0 s |

Prefix-cache hit rate was 77.05% at concurrency 4 and 99.90% when the
requests run sequentially. Peak memory grew by 92 MiB per GPU with the cache
enabled, and `num_gpu_blocks` / `block_size` were identical in both arms.

The regression test that locks this behaviour is
`tests/v1/core/test_prefix_caching.py::test_prefill_hybrid_model_mamba_align_reuses_state_at_step_boundary`
(1 step -> 0, 2 steps -> 1 step, 3 steps -> 2 steps).

## Prefix Cache Defaults Differ Between Server and In-Process Paths

- The OpenAI server path enables prefix caching automatically for models with
  linear attention (`vllm/engine/arg_utils.py:1770`), which then forces
  `mamba_cache_mode="align"`.
- The in-process `LLM` path used by every benchmark here leaves
  `enable_prefix_caching=False`.

Consequence: every 64K benchmark collected so far measured a **cold**
context. Any performance claim has to state whether prefix caching was on,
because the production default is on and the hit-path numbers are an order of
magnitude different.

## Stability Finding: Inference-Time Triton JIT Can Kill the Engine

The first run of the concurrency sweep died 61 s into serving. The worker
logged, in the same second:

```text
WARNING [jit_monitor.py:103] Triton kernel JIT compilation during inference:
fused_moe_kernel. This causes a latency spike; consider extending warmup to
cover this shape/config.
ERROR   [multiproc_executor.py:968] WorkerProc hit an exception.
  File "vllm/v1/attention/backends/flash_attn_v100.py", line 7111,
    in _flash_v100_prefill_with_prefix
    out_view[start:end].copy_(out_seq.squeeze(0))
torch.AcceleratorError: CUDA error: invalid argument
```

The EngineCore then died and the scheduler raised a secondary `KeyError` at
`vllm/v1/core/sched/scheduler.py:1608`. Facts that constrain the cause:

1. The failing forward went through `vllm/compilation/cuda_graph.py:289`, the
   branch that runs **without** CUDA graph capture/replay, so this was not an
   illegal operation during graph capture.
2. Re-running the identical workload compiled `fused_moe_kernel` again
   (the Triton `jit_post_compile_hook` only fires on a real compile) but the
   engine survived, so the failure is **not deterministic**.
3. A standalone probe that calls the unquantized Triton `fused_moe` with the
   model dimensions (hidden 2048, intermediate 512, 256 experts, top-k 8)
   launches and synchronizes successfully at 2048 / 4096 / 8192 / 16384 /
   32768 tokens, so the kernel does not simply fail to launch on V100 for
   large token counts.

The practical rule for this route: the first request that reaches a MoE token
count the engine warmup did not cover may crash the engine, and "it worked
once" is not evidence that it is safe.

The cold-start gate was executed and passes. Running the same 12-cell sweep
with an empty `TRITON_CACHE_DIR` moved most Triton compiles into the engine
warmup (the JIT monitor is only activated after warmup) and produced **zero**
crashes. Ten of the twelve cells matched the warm-cache run within 0.4% on
TPOT and throughput; the two exceptions are the first wave of a new batch
shape, where CUDA graph capture and the first compile add a one-off cost.

The cold start does **not** remove inference-time JIT. Cross-checking four
logs (the crash run, both async arms and the cold start) shows the
inference-time compile happens **exactly once per run, at the concurrency
1 -> 2 transition**, and never on a prompt-length change (8192 -> 16384 ->
32768 -> 65536 at concurrency 1 never triggers it). The first wave of that
cell therefore pays the compile: 2.959 s versus a 1.636 s steady state with
a cold Triton cache, 3.890 s versus 1.903 s with `async_scheduling=false`,
and 1.651 s versus 1.637 s when the specialization was already cached.

The consequence for a rollout is that the coverage has to include the
**target concurrency**, not just the target prompt lengths: a service that
only warms one context length still compiles on the first request that
raises the batch size. `--warmup-all-shapes` exists for that reason, and
`scripts/analyze_first_wave.py` in the notes repository compares the first
wave of every cell with its steady state and counts inference-time JIT
events.

The gate was then executed and passes. With an empty Triton cache and
`--warmup-all-shapes`, the compile moves into the warmup phase and the
measured phase is clean:

| run | JIT in warmup | JIT in measured phase | first wave of the 2x8192 cell |
| --- | ---: | ---: | ---: |
| cold start, first shape only | 0 | 1 | 2.959 s (1.81x steady state) |
| `--warmup-all-shapes` | 1 | **0** | **1.521 s** (0.93x) |

The other eleven cells match the cold-start run within 0.9% on TPOT and
throughput, and the KV capacity is identical (`num_gpu_blocks=944`,
`block_size=16`). Peak GPU memory grows by 256 MiB per card because the
warmup exercises twelve shapes instead of one.

One of those cells needs a correction: the cold-start run reports
TPOT 17.458 ms for 2 concurrent requests at 8192 tokens, while the warmup
run reports 13.930 ms. The cold-start number is **contaminated** -- the
1.32 s compile in the first wave of round 0 is averaged into the TPOT and
throughput of that round's eight requests. The clean value is 13.930 ms.

A unit-level probe (`scripts/probe_moe_specialization.py` in the notes
repository) explains the trigger. Counting real Triton compilations through
`jit_post_compile_hook` over an empty cache shows that `fused_moe_kernel`
has only five specialization buckets between 1 and 32768 tokens:

| tokens | new compilations | bucket |
| ---: | ---: | --- |
| 1 | 2 | own bucket (`x == 1`) -- covered by the engine warmup |
| 2 | 2 | **new bucket** -- the runtime JIT at the 1 -> 2 transition |
| 3, 4, 8 | 0 | reuse the `tokens=2` bucket -- why 2 -> 4 does not compile again |
| 16 | 2 | new bucket (`x % 16 == 0`) |
| 17 | 2 | new bucket (the MoE config changes with the token count) |
| 32, 64 | 0 | reuse the `tokens=16` bucket |
| 2048 | 2 | new bucket (large prefill selects another block config) |
| 8192, 16384, 32768 | 0 | reuse the `tokens=2048` bucket |

This matches the runtime observations exactly: a decode batch of 1 token
hits the bucket the engine warmup already compiled, a decode batch of 2
tokens opens a new one, a decode batch of 4 tokens reuses it, and the
prefill side always lands on a 16-multiple bucket that is already compiled.

That gives an actionable mitigation: before a rollout that changes the MoE
token counts, start the engine once with an empty Triton cache over the
target (concurrency, prompt length) combinations **and** warm each target
concurrency, so the compilation is baked into the warmup instead of
happening on a live request.

## Async Scheduling Benefit Depends on Concurrency and Context Length

Async scheduling is already the default when there is no conflict
(`vllm/config/vllm.py`), so no default change is needed. The measured benefit
shrinks as the workload gets more parallel and the context gets longer,
because the bottleneck moves from host scheduling to prefill compute:

| concurrency | input len | TPOT async on | TPOT async off | TPOT delta |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 65536 | 10.725 ms | 14.930 ms | -28.2% |
| 2 | 65536 | 83.173 ms | 87.526 ms | -5.0% |
| 4 | 65536 | 260.024 ms | 265.255 ms | -2.0% |

Prefill is unaffected (within 0.4%) and the KV capacity is identical in both
arms (`num_gpu_blocks=944`, `block_size=16`). Raising concurrency also lowers
aggregate throughput for long prompts: at 64K, four concurrent requests reach
6.92 tok/s end to end versus 11.05 tok/s for a single request, because the
16384-token chunked-prefill budget is split across the requests.

## Output Hashes Need a Reproducible Setup

The compatibility matrix (sampling x async scheduling) shows that sampled
output is token-for-token identical with async scheduling on and off, but
greedy output on the synthetic long prompt differs in a single token inside
the repetition loop the model falls into:

| sampling | differing tokens vs the other async arm |
| --- | --- |
| greedy, 2 concurrent requests | 1 of 64 (position 16) |
| greedy, single request | 3 of 64 (positions 16, 34, 52) |
| sampled (temperature 0.8) | 0 of 64 |

The first difference is at token 16, the rest follow the 18-token repetition
period, and the tail of the output is identical. This is a numerical tie-break
inside a degenerate repetition, not a semantic change.

The same configuration also produces different greedy hashes across two
independent engine starts, because the block layout and the first-step
execution path differ. A token-hash gate is therefore only meaningful when it
compares either

- a real-text prompt with `--reset-prefix-cache-between-runs` (the 10-run
  async A/B used this and produced one hash for all 10 runs; the prefill
  chunk sweep repeats it with 3 chunk sizes x 3 runs and produces the same
  `f773aee033573316...` hash every time), or
- sampled outputs compared token by token, or
- two arms measured inside the same engine start.

Cross-start greedy hashes on the synthetic long prompt are an observation of
the degenerate mode, not a correctness gate.

## Reference

The full test report, the raw JSON, and the run scripts live in the
companion notes repository:
`vllm-notes/projects/sm70-tp4/` (`docs/sm70_tp4_test_report.md`,
`docs/sm70_tp4_optimization_plan.md`, `results/tp4-workload-20261118/`).
