# Performance results — DSv4.1 prefix-tree port, single case

One-case rerun of the prior measured GRPO-8 MoE case on the ported branch,
validating that moving all DSv4.1 tree support into verl reproduces the
prototype-harness result. Sources: this run's events
(`.analysis/verl-dsv41-port/one_case_events.jsonl`, lines 1–29: audit
metadata then JSON events) vs the reference row (row 2 of
`.analysis/verl-csa2-v2/moe-evidence/audit_postfix_10k_20k_40k.rows.jsonl`,
with per-module figures from the prototype's
`tests/verl_csa2/grpo_moe_results.jsonl`).

## Configuration and provenance

- Opt-in fields (default-off; stock behavior unchanged otherwise):
  `use_prefix_tree=True` + `prefix_tree_attention="dsv41"` (new value of the
  existing string field). Constraints enforced fail-closed: static contiguous
  CP only (CP1/CP2), TP=1, DSv4.1 ratio-2 CSA2 hybrid model only, real
  packing, no CUDA graph, no vision, no MTP.
- Case: GRPO-8 sequences of 10,000 tokens, 30% shared prefix, CP2/EP2, BF16,
  384 experts (top-6 + shared, width 5120, FFN 2304), `matched-fused-tiles`
  (both arms run the same selection kernels; the control is installed with an
  invocation counter and asserted active), warmup 2, steps 5, ABBA wall-clock
  with two blocks per arm. Original seeds retained from the reference run:
  model 1337, token rows 4100 + int(1000·share) = 4400, expert shards
  5100 + EP rank, inputs 5500 + int(1000·share) = 5800.
- Tested revisions: stock Megatron-LM dsv41 `a944e4fc873c3235c1e33f760d06020f0ef4d37a`;
  verl branch `verl_prefix_tree_dsv41` @ `fddbc640837bcda948f16c92ddd2740ff4c873a9`
  (worker glue 3c25d9db + 9101a2be, runtime package 389bafd9, this test
  harness 58b40472 + b1c3aabe + fddbc640). Job `verl-dsv41-grpo8-10k-ep2-mt-1214`
  (exit 0, single launch). Hardware: NVIDIA H20-3e, torch-cuda 12.9,
  nvidia-cudnn-frontend 1.27.0, nvidia-cublas-cu12 12.9.1.4.
- Reproduction environment: stage root on `PYTHONPATH="$PWD"` only;
  `TRITON_F32_DEFAULT=ieee`, `NVIDIA_TF32_OVERRIDE=0`,
  `VERL_USE_EXTERNAL_PLUGINS=none`; `MEGATRON_LM_ROOT`, `VERL_ROOT` and
  `VERL_USE_EXTERNAL_MODULES` unset (no root overrides).

## Timing (ms/step, ABBA two blocks/arm)

| Part | Reference packed / tree | Port packed / tree | Reference speedup | Port speedup |
| --- | ---: | ---: | ---: | ---: |
| Combined | 944.579 / 705.765 | 945.142 / 708.292 | 1.3384× | 1.3344× |
| Attention | 425.437 / 319.675 | 424.928 / 319.147 | 1.3308× | 1.3314× |
| MoE | 522.608 / 390.602 | 522.610 / 390.229 | 1.3380× | 1.3392× |

Equal-cost harmonic estimates (2 / (1/S_attn + 1/S_moe)), clearly distinct
from the measured combined figures: reference estimate 1.3344 vs reference
measured combined 1.3384×; port estimate 1.3353 vs port measured combined
1.3344×. Peak memory (bench `torch.cuda.max_memory_allocated()`, no
subtraction; reference / port, GiB): combined 49.756 / 49.756 and
44.044 / 44.044 (identical only to the rounded figures shown; the underlying
counters differ slightly between runs). No cross-run tensor equality is
claimed anywhere; every parity gate below is tree-vs-packed within this run.

## Correctness (exact-gate parity, this run)

Exact selections and routing: `wrong_topk` = 0 (the tree arm's selections
equal the mapped packed-arm selections exactly) and `wrong_routes` = 0 (MoE
routing identical); the restored forward output is numerically exact vs the
packed arm in this run (`output_max` = 0.0); `loss_abs` =
2.000888343900442e-11 (same value the reference run recorded); repeat-call
selection stability: 0 diffs. Selection-diagnostic counters are zero in
matched mode by construction (both arms share the selection kernels), so
they gate internal consistency here rather than serving as an independent
selection diagnostic.

## Elementwise gradient statistics (new in this run, outside timing)

Streamed FP32 chunks, relative value `|g_tree − g_packed| / max(|g_packed|, ε)`
with **ε = 1e-12**; near-zero packed elements are not clipped, so `rel_max`
can be large where `|g_packed| < ε` — the gate remains the zero-violation
`isclose(atol 2e-4, rtol 4e-2)` bound, which passed. Cross-rank: SUM for
EP-sharded entries, MAX for CP-replicated entries (never double-counted).

| Scope | Elements | abs_max | abs_mean | rel_max | rel_mean | rel L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parameters (398, both EP shards) | 13,758,761,280 | 7.451e-9 | 1.659e-11 | 4656.6 | 0.01405 | — |
| Input gradient (59,000 real rows; padding stripped) | 302,080,000 | 3.492e-10 | 1.329e-12 | 101.86 | 0.001172 | 0.002454 |
| Forward output (all restored rows) | 409,600,000 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 (bit-exact) |

Per-module relative L2 (`‖g_tree − g_packed‖ / ‖g_packed‖`), rank-0 emitted,
reference vs port (8 decimals; the elementwise tables above, in contrast,
aggregate over both EP shards):

| Module | Reference | Port |
| --- | ---: | ---: |
| attn.core_attention | 0.00583490 | 0.00583481 |
| attn.kv_layernorm | 0.00556490 | 0.00556450 |
| attn.linear_kv_proj | 0.00590965 | 0.00591092 |
| attn.linear_o_group_proj | 0.00412853 | 0.00412853 |
| attn.linear_proj | 0.00390456 | 0.00390456 |
| attn.linear_q_down_proj | 0.00541988 | 0.00541988 |
| attn.linear_q_up_proj | 0.00503021 | 0.00503021 |
| attn.q_layernorm | 0.00518576 | 0.00518576 |
| moe.experts | 0.00291707 | 0.00291707 |
| moe.router | 0.00362861 | 0.00362861 |
| moe.shared_experts | 0.00378430 | 0.00378430 |
| **Mean (11 modules)** | **0.00466440** | **0.00466447** |

Largest module difference: `attn.linear_kv_proj`, +1.2653e-6 (reference
0.00590965 → port 0.00591092); most modules are identical to 8 decimals.
Parameter aggregate argmax elementwise abs module:
`moe.shared_experts.linear_fc1.weight`.

Setup (single first call, includes first-use library warm-up; not a
like-for-like gate): reference packed/tree 0.95 / 58.53 ms, port 48.82 /
50.24 ms. Batch: 59,000 real tokens, 59,392 padded tree rows, 80,000 packed
rows (identical in both runs).

## Scope and non-goals

This run covers the `matched-fused-tiles` single-layer attention + MoE
forward+backward comparison only — both arms run the same selection kernels,
and the tree arm's fused (path-mode) selection kernel was exercised by the
run, though dedicated supervision of that kernel beyond this run's gates was
not performed. It does **not** cover: native cuDNN selection in the packed
arm (`best-stock-fused`; recorded separately as failing parity in the
reference campaign), the full trainer, optimizer, KL/LCE path or logprob
parity, the >65535-row rope chunking path, or any share/length other than
30% at 10k.
