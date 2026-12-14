# DSv4.1 prefix-tree tests, harness and one-case benchmark

Measured result of the single-case GPU rerun on this branch (vs the
prototype-harness reference): **[PERFTEST.md](PERFTEST.md)**.

This directory owns the test surface of the DSv4.1 CSA2 ratio-two prefix-tree
port into verl (branch `verl_prefix_tree_dsv41`): focused CPU regressions, the
import-provenance helper, the streamed gradient statistics, and the single
measured GPU benchmark case. Everything DSv4.1-tree comes from the verl side
(`verl.utils.prefix_tree.dsv41` + the worker glue `dsv41_forward.py`); the
model comes from **clean stock Megatron-LM dsv41** (`a944e4fc873c3235c1e33f760d06020f0ef4d37a`).
No prototype module, no handwritten parallel path, and no raw `.patch` is ever
imported.

## Contents

| File | Purpose |
| --- | --- |
| `bench_grpo_moe.py` | The single measured GPU benchmark case (see below). |
| `megatron_support.py` | Resolves and verifies the clean stock Megatron root; import-provenance gate. |
| `grad_stats.py` | Streamed elementwise gradient statistics (abs/rel max/mean, relative L2). |
| `test_grad_stats_on_cpu.py` | CPU regressions for the statistics accumulator. |
| `test_dsv41_glue_on_cpu.py` | CPU regressions for the worker glue (`prepare_dsv41` / `dsv41_tree_post_processing`). |
| `test_prefix_rotary_on_cpu.py` | CPU regression for explicit DSv4.1 prefix rotations (needs a real megatron install). |
| `conftest.py` | Strictly scoped megatron stubs for the glue tests on hosts without megatron. |

## CPU tests

```bash
python3 -m pytest tests/prefix_tree/dsv41 -q
```

- The glue tests import the real worker glue under scoped megatron stubs; the
  `dsv41_glue` fixture removes every module imported under the stubs on
  teardown, so **no unrelated pytest module in the same session ever sees a
  stub megatron**. With a real megatron importable, no stubs are installed.
- The rotary tests exercise the real stock `apply_rotary_pos_emb`; they skip
  on hosts without a real megatron install (plain CPU CI) and run on CPU
  wherever megatron is installed, exactly as the prototype test did.
- Covered: per-reader rolled next-token labels in original sample order under
  a permuted `leaf_to_sample`; divergence-free exact restore + label logprobs;
  boundary-sentinel consistency for strict prefixes; the local `padding_mask`
  merged into `model_kwargs` (and refusal of a pre-existing one); prepopulated
  position IDs threaded through the packed batch; tensor-device access (CPU
  tensors end to end); fail-closed guards (vision/MTP, missing subtrie,
  non-DSv4.1 model, rotary table/type/shape guards); `post_process=False` and
  `ctx=None` passthroughs; the statistics accumulator (FP32 chunk parity,
  epsilon behavior near zero, guards).

## The one measured benchmark case (GPU)

Exactly the prior reference run (`verl-csa2-grpo8-10k-ep2-g-mt-1214`,
`matched-fused-tiles`): **GRPO-8 sequences of 10000 tokens, 30% shared
prefix, CP2/EP2, BF16, 384 experts (top-6 + shared), hidden width 5120,
warmup 2, steps 5**, ABBA wall-clock with two blocks per arm. One case, no
sweep. The defaults encode it:

```bash
# Stage root (stock megatron/ + stock tests/ + this directory + staged verl/)
TRITON_F32_DEFAULT=ieee NVIDIA_TF32_OVERRIDE=0 VERL_USE_EXTERNAL_PLUGINS=none \
PYTHONPATH="$PWD" python3 -m torch.distributed.run --standalone \
    --nproc-per-node=2 tests/prefix_tree/dsv41/bench_grpo_moe.py \
    --lengths 10000 --shares 0.3 --warmup 2 --steps 5 \
    --selector matched-fused-tiles
```

No root-override environment variables are required (`MEGATRON_LM_ROOT` is
optional; `VERL_ROOT` is never read); the measured run additionally set the
precision and plugin environment shown in the command above
(`TRITON_F32_DEFAULT=ieee`, `NVIDIA_TF32_OVERRIDE=0`,
`VERL_USE_EXTERNAL_PLUGINS=none` — see PERFTEST.md). The tree arm drives the
**same** prefix-batch → marked `PackedSeqParams` preparation helper the real
worker
threads to the model boundary (`prepare_prefix_attention`, passed as the
stock `packed_seq_params` kwarg), not a layer-only `prefix_batch=` shortcut.
Unmarked runs take the untouched stock path.

**Recorded reference (H20-3e, torch-cuda 12.9, cudnn-frontend 1.27.0)**,
emitted in the `config` event for direct comparison: packed 944.579 ms vs
tree 705.765 ms combined (1.338×), attention 425.437 vs 319.675 ms, MoE
522.608 vs 390.602 ms, `output_max` 0.0, `loss_abs` 2.0009e-11,
`wrong_topk` = `wrong_routes` = 0, per-module relative-L2 gradient error max
0.005910 (`attn.linear_kv_proj`), unweighted mean 0.004664.

### Import provenance (a gate, not a convention)

`megatron_support` resolves and verifies the clean stock Megatron root
(`MEGATRON_LM_ROOT` → this verl root when it merges a `megatron/` tree →
sibling checkout → importable `megatron.core` origin), **refuses** any root
still containing prototype prefix modules, and **refuses** to run when a
foreign `tests` package is already imported. The bench imports and verifies
the stock Megatron side strictly **before** importing the verl adapter, and
emits both origins (plus per-symbol origins) in the `provenance` event.
Stock `tests.unit_tests` helpers (`Utils`, `_layer`, `_packed`) resolve under
the Megatron root only — never shadowed by verl's own `tests` package.

### Parity gate (tolerances unchanged from the reference run)

Zero `wrong_topk` / `wrong_routes`; `assert_close` gates: loss
atol 3e-6 / rtol 3e-5, outputs atol 2e-2 / rtol 3e-2, input gradient
atol 2e-4 / rtol 4e-2 (via the address scatter), per-parameter gradients via
the zero-violation `isclose(atol 2e-4, rtol 4e-2)` gate plus per-module
relative-L2 < 0.5; the matched-tiles control must actually intercept
(asserted with an invocation counter, scoped to `--selector
matched-fused-tiles`); the adapter's `restore_prefix_output` round-trip must
reproduce the packed arm's per-sample rows.

### Elementwise gradient statistics (outside timing, same run)

Within the existing streamed FP32 verification chunks the bench accumulates,
from **separate parameter-only and input-only accumulators** (so the parameter
aggregate never includes the input rows and vice versa; guarded by
`test_separate_accumulators_keep_aggregate_counts_independent`), per parameter
and for the input gradient and the forward output separately: elementwise
`|Δ|/max(|packed|, ε)` with **ε = 1e-12** documented (near-zero packed
elements are *not* clipped — `rel_*` can legitimately be huge there; the gate
remains the zero-violation `isclose` bound), plus abs/rel max and mean and a
relative L2. Cross-rank aggregation over the verification group: **SUM** for
EP-sharded entries (each element on exactly one shard), **MAX** for
CP-replicated entries (identical after the CP all-reduce, so never counted
twice); maxima always MAX. Reductions run on the gradients' device (NCCL
cannot all-reduce CPU tensors). Emitted on dedicated lines with global counts:
`grad_stats_parameters` (parameter-only aggregate over both EP shards +
argmax modules + count) and `grad_stats_input` (input gradient over real rows
only — alignment padding stripped — plus the forward-output stats over ALL
restored rows and their aggregate count). No per-parameter JSON line. Nothing
large is saved; only per-name scalars.

## Attribution

`bench_grpo_moe.py` and `test_prefix_rotary_on_cpu.py` are adapted from the
Megatron-LM-tree-csa2 prototype harness (NVIDIA CORPORATION & AFFILIATES,
commit 8202115171); the original copyright is retained in their headers.
