# SM70 TP4 Communication and Compute Follow-up

This ledger records the follow-up analysis for the Qwen3.6-35B-A3B-AWQ TP4
long-context route on four V100-SXM2 GPUs. It focuses on communication/compute
overlap, remaining compute opportunities, and host-side decode overhead. The
route is TP4 with CUDA graphs and FP8 E5M2 KV; it does not use the sparse EP
backend.

## Evidence

The source trace is:

```text
/tmp/sm70_current/torch_profile2/
dp0_pp0_tp0_dcp0_ep0_rank0.1794972614894388152.pt.trace.json.gz
```

The workload is 64K input, 64 generated tokens, 8x8192 prefill chunks, one
request, and no MTP. The phase annotation parser counted only kernels inside
`execute_context_*` annotations. Kernel names are approximate category
boundaries; for example, the GEMM category includes MoE GEMMs while the MoE
category mainly contains routing, permutation, and finalize kernels.

## Timeline Findings

- All 100,448 traced kernels run on stream 19. Communication kernels have zero
  time-union overlap with other kernels.
- Total communication kernel time is 372.7 ms, but that includes both the
  4.53 s prefill phase and 63 decode steps.
- Prefill communication is 333.7 ms, or 7.3% of 4.53 s CUDA kernel time. The
  eight chunks use NCCL `AllReduce` and spend only 34.7 ms in same-stream gaps.
- Steady decode communication is only about 55-60 us per step, or 0.7-0.8% of
  the 7.5-7.7 ms GPU kernel time. Communication is not the decode bottleneck.
- The apparent 81 ms same-stream gap in the whole trace is concentrated in
  startup and prefill bookkeeping, not immediately around communication. The
  median gap before or after a communication kernel is only about 0.4 us.

Interpretation:

1. A generic "move communication to another stream" change has no independent
   work to overlap on this route. The model is already effectively serialized
   on one stream.
2. The useful communication target is the AgRs variable collective protocol
   cost, not TP all-reduce overlap.
3. The measured `fuse_gemm_comms` and `fuse_allreduce_rms` defaults are
   expected for this route:
   - `fuse_gemm_comms` is dense-model-only in the optimization defaults, and
     this model is MoE.
   - `AsyncTPPass` also depends on sequence parallelism and symmetric-memory
       fused GEMM collectives; no SM70 policy table exists for it.
   - The generic FlashInfer all-reduce+RMS fusion gate is SM90/SM100-only.
       The existing SM70 exception is TP2/Gemma-specific and does not apply to
       this TP4/Qwen route.

## AgRs Variable Collective Opportunity

The padded-collective probe measured four ranks, hidden size 2048, top-k 8,
and three skew shapes. The comparison is variable-size AgRs dispatch against
an equal-size collective padded to the maximum rank count.

| Shape | Dispatch p50 | Pipelined dispatch | Combine p50 |
|---|---:|---:|---:|
| `[5,4,4,4]` | 410.7 -> 201.6 us | 286.7 -> 126.6 us | 241.2 -> 190.4 us |
| `[8,4,4,4]` | 492.7 -> 260.5 us | 303.3 -> 163.1 us | 274.0 -> 239.6 us |
| `[16,4,4,4]` | 641.0 -> 284.0 us | 366.4 -> 170.4 us | 310.6 -> 256.6 us |

Artifacts:

```text
/tmp/sm70_current/padded_collective_probe.json
/tmp/sm70_padded_collective_probe.py
```

The `[8,4,4,4]` case is the best production experiment because all ranks send
the same global byte count after padding, so the saving comes from replacing
four grouped broadcasts/reduces with one standard all-gather/reduce-scatter.
The `[16,4,4,4]` case sends about 2.29x the logical bytes and is therefore a
memory-bandwidth tradeoff rather than a clear win.

Required experiment gates:

1. Implement the candidate behind a default-off environment gate in
   `AgRsAll2AllManager`, not in the generic collective wrapper.
2. Pad to fixed buckets (8/16/32 tokens per rank) instead of a per-step dynamic
   maximum, so graph capture and buffer allocation remain stable.
3. Add rank-local padding/unpadding and slice after combine. Prove that padded
   rows never reach router selection or MoE GEMM.
4. Compare variable, fixed-bucket padding, and max-padding in the same process.
   Record collective bytes, dispatch/combine latency, TPOT, prefill time, and
   peak memory.
5. Require an unprofiled three-repeat endpoint win and unchanged token output
   before changing the default.

## Remaining Compute Opportunities

### Prefill

The 8x8192 prefill chunks have approximately 4.53 s CUDA kernel time:

| Category | Share |
|---|---:|
| Full attention | 34.4% |
| GEMM (including MoE GEMM) | 25.6% |
| MoE routing/permute/finalize | 14.4% |
| GDN | 7.7% |
| TP all-reduce | 7.3% |
| Other | 10.6% |

The first experiments should be:

1. A/B `max_num_batched_tokens=4096/8192/16384` while holding model, KV dtype,
   request, and graph policy fixed. Measure prefill time and peak memory.
2. Re-run a cache-aware DP-routing long-conversation workload with prefix
   caching enabled. The existing 64K benchmark explicitly reset or avoided
   prefix-cache hits, so it cannot answer repeated-context performance.
3. Do not restart the already-rejected tile-level GEMM/all-reduce overlap:
   `sm70_tile_runtime_exploration.md` measured 2.1-32.8% end-to-end
   regressions because reducer CTAs block or compete with Tensor Core CTAs.

### Decode

For steady decode, excluding the first warmup step, the CUDA kernel categories
are approximately:

| Category | Share |
|---|---:|
| GEMM (including MoE GEMM and LM head) | 33.5% |
| Full attention | 26.3% |
| Other | 13.5% |
| MoE routing/permute/finalize | 12.3% |
| Elementwise/copy/gather/scatter | 7.1% |
| GDN | 3.4% |
| Triton other | 3.1% |
| Communication | 0.8% |

The current AWQ MoE route already uses the accepted batched GEMM and
single-token compact path. The fixed-dispatch selector records
`awq_moe_tune_max_tokens=128`; no valid tuning evidence exists for changing it.
Any tuning experiment must preserve output or token-hash parity and be judged
by unprofiled TPOT, not by a repeated-weight microbenchmark.

The main compute candidates are:

1. Split the 33.5% GEMM bucket into dense projection, MoE W13/W2, LM head, and
   split-K reduction. A custom AR kernel is currently misclassified as "other"
   in the earlier broad summary; after moving it to communication, custom AR is
   about 0.56 ms over 64 steady steps.
2. Fuse or eliminate repeated small elementwise/index kernels. The 7.1%
   elementwise/copy category is more promising than communication for decode.
3. Reuse the DeepSeek compact grouped-top-k lesson only after proving exactness
   for the AWQ route: group the active top-k experts into one W13 launch and one
   W2 launch rather than per-expert dispatch.
4. Do not use auxiliary-stream speedups as acceptance evidence. The
   DeepSeek MXFP4 ledger records an operator that became faster on a side
   stream but regressed the full overlapped model by about 0.556 ms/token.

## Host/Scheduler Overhead

Production decode TPOT is 11.159 ms. The profiler's 62 steady decode phases
average 8.064 ms and have median 7.847 ms. The approximate graph-external
cost is therefore 3.1 ms/token.

The next diagnostic should add NVTX spans around:

- scheduler queue update and batch construction;
- CUDA graph dispatch and replay submission;
- sampler and sampled-token D2H copy;
- request output processing and detokenization.

The existing `AsyncGPUModelRunnerOutput` already overlaps device-to-host output
copies on `async_output_copy_stream`. Async scheduling can be tested through
`--async-scheduling`, but the acceptance metric must remain unprofiled TPOT.
An offline `LLM.generate` benchmark does not exercise the full API/detokenizer
path, so a serving benchmark is required for frontend-side conclusions.

## Current Recommendation

1. Keep FP8 E5M2 KV for 64K long-context serving, but retain the documented
   16K prefill regression warning.
2. Do not invest further in generic TP communication/compute overlap for this
   route; decode communication is under 1% and has no independent work stream.
3. Prioritize the fixed-bucket AgRs padded collective experiment only for
   EP/DP workloads with material rank-size skew. It is a protocol-cost
   optimization, not a byte-saving optimization.
4. For prefill, run the chunk-size sweep and a cache-aware repeated-context
   benchmark before writing new attention kernels.
5. For decode, attack GEMM tactic selection and small-kernel fusion, then
   quantify host-side costs with NVTX. Do not use profiler kernel time or
   auxiliary-stream microbenchmarks as endpoint gates.
