# Copyright 2025 Meituan Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from the Megatron-LM-tree-csa2 prototype harness
# (tests/verl_csa2/bench_grpo_moe.py, tests/verl_csa2/bench_layer.py and
# tests/unit_tests/.../test_verl_csa2_parity.py at commit 8202115171).

"""GRPO-8 V4.1 ratio-two attention + routed/shared experts benchmark, single case.

Ported from the Megatron-LM-tree-csa2 prototype harness (tests/verl_csa2/
bench_grpo_moe.py @ 8202115171) to the verl tree: the model comes from CLEAN
STOCK Megatron-LM dsv41 (a944e4fc873c3235c1e33f760d06020f0ef4d37a) and every
piece of DSv4.1 prefix-tree support comes from the migrated verl adapter
(verl.utils.prefix_tree.dsv41). No prototype module and no handwritten
parallel path is imported; no raw .patch is applied.

One measured case, exactly the prior reference run
(verl-csa2-grpo8-10k-ep2-g-mt-1214, matched-fused-tiles):
GRPO-8 sequences of 10000 tokens, 30% shared prefix, CP2/EP2, BF16, 384
experts (top-6 + shared), hidden width 5120, warmup 2, steps 5, ABBA
wall-clock with two blocks per arm. The tree arm drives the SAME
prefix->marked packed_seq_params preparation helper the real verl worker
threads to the model boundary (not a layer-only ``prefix_batch=`` shortcut),
with the same projections, control selector interception and seeds as the
reference run. RECORDED (H20-3e, torch-cuda 12.9, cudnn-frontend 1.27.0):
packed 944.579 ms vs tree 705.765 ms combined (1.338x), attention 425.437 vs
319.675 ms, MoE 522.608 vs 390.602 ms, output_max 0.0, loss_abs 2.0009e-11,
wrong_topk = wrong_routes = 0, per-module relative L2 gradient error max
0.005910 (attn.linear_kv_proj), unweighted mean 0.004664.

Import order is a provenance gate: ``megatron_support`` resolves and verifies
the clean stock Megatron root (refusing prototype modules and foreign
``tests`` packages) BEFORE any stock import, and the verl adapter is imported
strictly after that verification. The emitted ``provenance`` event records
both origins and that order. Run (stage root on PYTHONPATH, stock tests/
beside this directory):

  PYTHONPATH="$PWD" python3 -m torch.distributed.run --standalone \
      --nproc-per-node=2 tests/prefix_tree/dsv41/bench_grpo_moe.py \
      --lengths 10000 --shares 0.3 --warmup 2 --steps 5 \
      --selector matched-fused-tiles
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from functools import partial
from types import SimpleNamespace

import megatron_support as ms
import torch
import torch.distributed as dist
from grad_stats import GradStatsAccumulator
from torch.nn import functional as F

# --- clean stock Megatron: resolve, verify, then import (provenance gate 1) ---
_MEGATRON_ROOT = ms.resolve_megatron_root()
_STOCK = ms.import_stock_tests(_MEGATRON_ROOT)
Utils = _STOCK["tests.unit_tests.test_utilities"].Utils
_stock_csa2 = _STOCK["tests.unit_tests.transformer.experimental_attention_variant.test_csa2"]
_layer, _packed = _stock_csa2._layer, _stock_csa2._packed

from megatron.core.extensions.transformer_engine_spec_provider import (  # noqa: E402
    TESpecProvider,
)
from megatron.core.models.gpt.moe_module_specs import (  # noqa: E402
    get_moe_module_spec_for_backend,
)
from megatron.core.process_groups_config import ProcessGroupCollection  # noqa: E402
from megatron.core.tensor_parallel.random import (  # noqa: E402
    model_parallel_cuda_manual_seed,
)
from megatron.core.transformer.experimental_attention_variant.csa2 import (  # noqa: E402
    CSA2State,
)
from megatron.core.transformer.experimental_attention_variant.dsa_fused_safety import (  # noqa: E402
    FUSED_INDEXER_MAX_SAFE_ROWS,
)
from megatron.core.transformer.moe.experts import TEGroupedMLP  # noqa: E402
from megatron.core.transformer.moe.moe_layer import MoELayer  # noqa: E402

# --- migrated verl adapter: strictly AFTER the stock verification above ------
# (provenance gate 2; fail closed if the port is missing or incomplete)
from verl.utils.prefix_tree import dsv41 as adapter  # noqa: E402
from verl.utils.prefix_tree.dsv41 import fused_indexer  # noqa: E402
from verl.utils.prefix_tree.magi import restore_flat_to_nested  # noqa: E402
from verl.utils.prefix_tree.tree import PrefixSubTrie, PrefixTrie  # noqa: E402

_ADAPTER_SYMBOLS = (
    "SCORE_CHUNK_MAX_BYTES",
    "apply_dsv41_prefix_tree_patch",
    "build_prefix_batch",
    "fused_prefix_topk",
    "prepare_prefix_attention",
    "restore_prefix_output",
    "score_chunk",
    "select_compact_positions",
)
for _name in _ADAPTER_SYMBOLS:
    if not hasattr(adapter, _name):
        raise ImportError(
            f"verl.utils.prefix_tree.dsv41 is missing {_name!r}; the DSv4.1 "
            "prefix-tree port must land before this benchmark can run."
        )
_SCORE_CHUNK_MAX_BYTES = adapter.SCORE_CHUNK_MAX_BYTES
_score_chunk = adapter.score_chunk
select_compact_positions = adapter.select_compact_positions
apply_dsv41_prefix_tree_patch = adapter.apply_dsv41_prefix_tree_patch
build_prefix_batch = adapter.build_prefix_batch
prepare_prefix_attention = adapter.prepare_prefix_attention
restore_prefix_output = adapter.restore_prefix_output

GROUP = 8
WIDTH = 5120
FFN = 2304
TOP = 6

# Exact production arm from the prototype harness: real BF16 cuDNN FlashMLA
# sparse attention, stock V4.1 head dimensions, fused indexer.
FUSED = dict(
    dsa_kernel_backend="cudnn",
    apply_rope_fusion=True,
    hidden_size=128,
    num_attention_heads=64,
    v_head_dim=512,
    qk_pos_emb_head_dim=64,
    dsa_indexer_n_heads=32,
    dsa_indexer_head_dim=128,
    csa_window_size=64,
    dsa_indexer_topk=64,
)
CP2 = dict(
    context_parallel_size=2,
    cp_partition_mode="contiguous",
    sequence_packing_scheduler="dp_balanced",
    moe_token_dispatcher_type="alltoall",
)

# The single previously measured case (reference run on H20-3e) so the rerun
# can be compared without re-deriving the numbers from scratch.
RECORDED = dict(
    length=10000,
    share=0.3,
    cp=2,
    ep=2,
    experts=384,
    selector="matched-fused-tiles",
    warmup=2,
    steps=5,
    combined_ms=[944.5787869160995, 705.7649658760056],
    attention_ms=[425.43671999592334, 319.6752113988623],
    moe_ms=[522.6082641165704, 390.60169698204845],
    speedup_combined=1.3383758511499288,
    output_max=0.0,
    loss_abs=2.000888343900442e-11,
    wrong_topk=0,
    wrong_routes=0,
    grad_rel_l2_max=0.0059096507914526775,
    grad_rel_l2_max_module="attn.linear_kv_proj",
    grad_rel_l2_unweighted_mean=0.004664397890020192,
)


def library_versions():
    """Record the fused-kernel package versions that pin the 32,768-row defect."""
    import importlib.metadata

    versions = {"torch-cuda": torch.version.cuda}
    for package in ("nvidia-cudnn-frontend", "nvidia-cublas-cu12"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def adapter_provenance():
    """Where every adapter symbol this bench binds actually comes from.

    Callables and classes record their defining module file; plain constants
    (e.g. ``SCORE_CHUNK_MAX_BYTES``, an int) record their value instead —
    ``inspect.getfile`` on a constant would raise.
    """
    import inspect

    symbols = {}
    for name in _ADAPTER_SYMBOLS:
        obj = getattr(adapter, name)
        if inspect.ismodule(obj):
            symbols[name] = inspect.getfile(obj)
        elif inspect.isroutine(obj) or inspect.isclass(obj):
            try:
                symbols[name] = inspect.getfile(obj)
            except TypeError:
                symbols[name] = repr(obj)
        else:
            symbols[name] = repr(obj)
    return {
        "adapter_module": inspect.getfile(adapter),
        "fused_indexer_module": inspect.getfile(fused_indexer),
        "symbols": symbols,
        "stock_verified_before_adapter": True,
    }


class _CountedMatchedTopk:
    """Matched-tiles control with an invocation counter (asserted active)."""

    calls = 0

    def __call__(self, indexer, inputs):
        _CountedMatchedTopk.calls += 1
        return matched_fused_topk(indexer, inputs)


def matched_fused_topk(indexer, inputs):
    """Packed CP selection with the tree arm's Triton tiles and stable radix.

    Mirrors the adapter's fused prefix top-k CP branch and output contract
    exactly, replacing only the fused cuDNN Top-K with the same mode-0 score
    tiles and stable radix selection the fused prefix path uses, so both arms
    run the same selection kernels. Bench-local control; production code is
    untouched.
    """
    import triton

    assert inputs.candidates is None, "matched tiles control expects no candidates"
    assert inputs.thd_layout is not None and inputs.thd_layout.cp_size > 1
    q, k, weights = inputs.q, inputs.k, inputs.weights
    starts, visible = inputs.starts, inputs.visible
    width = min(indexer.topk, inputs.key_capacity)
    shape = (*inputs.output_shape, width)
    if q.shape[0] == 0 or width == 0 or inputs.max_keys == 0:
        return torch.full(shape, -1, dtype=torch.int32, device=q.device)
    assert indexer.precision == "bf16", "matched tiles require the BF16 indexer policy"
    # Host-known bound only: no device read of visible, so timed calls never sync.
    stride = triton.cdiv(max(inputs.max_keys, width), 8) * 8
    slots = torch.full(shape, -1, dtype=torch.int32, device=q.device)
    rows = max(1, _SCORE_CHUNK_MAX_BYTES // (stride * 4))
    for begin in range(0, q.shape[0], rows):
        sl = slice(begin, min(begin + rows, q.shape[0]))
        scores = _score_chunk(
            q[sl],
            k,
            weights[sl],
            starts[sl],
            visible[sl],
            starts[sl],
            visible[sl],
            width=inputs.max_keys,
            stride=stride,
            mode=0,
            block_size=1,
            selection=True,
        )
        picked, _ = select_compact_positions(scores, visible[sl], width)
        slots[sl] = picked
    thd_layout, compressed_layout = inputs.thd_layout, inputs.compressed_layout
    sequence_ids = thd_layout.sequence_ids.clamp_min(0)
    lengths = compressed_layout.cu_seqlens.diff()[sequence_ids].unsqueeze(-1)
    valid = (
        (slots >= 0) & (slots < torch.minimum(lengths, visible.unsqueeze(-1))) & thd_layout.valid_tokens.unsqueeze(-1)
    )
    indices = torch.where(valid, slots + starts.unsqueeze(-1), -1)
    sentinel = torch.iinfo(torch.int32).max
    indices = indices.masked_fill(indices < 0, sentinel).sort(dim=-1).values
    return indices.masked_fill(indices == sentinel, -1).int().contiguous()


def _assert_v41(attention):
    """Fail closed unless the layer is the DSv4.1 ratio-two CSA2 hybrid."""
    from megatron.core.transformer.experimental_attention_variant.csa2 import (  # noqa: E402
        CompressedSparseAttention2,
        CSA2Compressor,
        CSA2Indexer,
    )

    assert attention.config.dsv4_version == "v4.1"
    assert type(attention.core_attention) is CompressedSparseAttention2
    assert type(attention.core_attention.compressor) is CSA2Compressor
    assert type(attention.core_attention.indexer) is CSA2Indexer
    assert attention.core_attention.compress_ratio == attention._dsv4_compress_ratio == 2


def _batch(rows, cp_size=1, local_alignment=1):
    """Build a real verl prefix batch through the migrated adapter (never stock)."""
    samples = [torch.tensor(row) for row in rows]
    trie = PrefixTrie()
    for i, s in enumerate(samples):
        trie.insert(s.numpy(), i)
    trie.finalize()
    ends = [max(n.node_idx for n in trie if i in n.sequence_ids) for i in range(len(rows))]
    view = PrefixSubTrie(trie, ends, list(range(len(rows))), len(rows))
    return build_prefix_batch([s.cuda() for s in samples], view, cp_size=cp_size, local_alignment=local_alignment)


def build_models(pgs, experts):
    """Use the V4.1 test spec, with Flash paper §4.2.1 dimensions and learned routing."""
    torch.manual_seed(1337)
    opts = dict(FUSED)
    if pgs.cp.size() == 2:
        opts.update(CP2)
    opts.update(
        hidden_size=WIDTH,
        q_lora_rank=1280,
        o_groups=8,
        o_lora_rank=1024,
        dsa_indexer_topk=512,
        csa_window_size=128,
        dsa_indexer_loss_coeff=0.0,
        num_moe_experts=experts,
        moe_router_topk=TOP,
        moe_ffn_hidden_size=FFN,
        moe_shared_expert_intermediate_size=FFN,
        moe_token_dispatcher_type="alltoall",
        moe_grouped_gemm=True,
        moe_permute_fusion=True,
        moe_aux_loss_coeff=0.0,
        expert_model_parallel_size=pgs.ep.size(),
        use_cpu_initialization=False,
        perform_initialization=False,
    )
    attention = _layer(pgs, 2, torch.bfloat16, **opts)
    _assert_v41(attention)
    assert attention.core_attention.use_fused_kernels and attention.core_attention.indexer.use_fused_kernels
    build = get_moe_module_spec_for_backend(TESpecProvider(), num_experts=experts, moe_grouped_gemm=True)
    moe = build(config=attention.config, layer_number=1, pg_collection=pgs).cuda()
    assert isinstance(moe, MoELayer) and isinstance(moe.experts, TEGroupedMLP)
    assert moe.use_shared_expert and not moe.router.is_hash_layer
    assert moe.router.score_function == "sqrtsoftplus" and moe.router.topk == TOP
    assert moe.num_local_experts * pgs.ep.size() == experts
    for name, parameter in moe.experts.named_parameters():
        # TE stamps expert-parallel weights allreduce=False; the broadcast loop
        # and the gradient gate below both rely on exactly that flag.
        assert not getattr(parameter, "allreduce", True), name
    with torch.no_grad():
        for module in (attention, moe):
            for name, p in module.named_parameters():
                if "norm.weight" in name:
                    p.fill_(1)
                elif p.ndim == 1:
                    p.zero_()
                else:
                    p.normal_(std=0.012)
                if getattr(p, "allreduce", True):
                    dist.broadcast(p, 0, group=pgs.cp)
        # The expert shards are different; replicas (including router) are identical.
        torch.manual_seed(5100 + pgs.ep.rank())
        for p in moe.experts.parameters():
            p.normal_(std=0.012)
        moe.router.expert_bias.zero_()
    return attention, moe


def build_rows(batch, length, share):
    """Same token rows as the reference run (seed 4100 + int(share*1000))."""
    shared = int(share * length)
    gen = torch.Generator().manual_seed(4100 + int(share * 1000))
    common = torch.randint(1000, 5000, (shared,), generator=gen).tolist()
    tails = (10_000 + torch.arange(batch * (length - shared))).tolist()
    return [common + tails[i * (length - shared) : (i + 1) * (length - shared)] for i in range(batch)]


def emit(rank, obj):
    if rank == 0:
        print(json.dumps(obj), flush=True)


def gather(x, group):
    if group.size() == 1:
        return x
    result = x.new_empty((x.shape[0] * group.size(), *x.shape[1:]))
    dist.all_gather_into_tensor(result, x.contiguous(), group=group)
    return result


def timed_blocks(step, part, args, group):
    """ABBA with no cross-arm launch queue or synchronization inside a step."""
    result = [[], []]
    peak = [0, 0]
    for arm in (0, 1, 1, 0):
        for _ in range(args.warmup):
            step(arm, part)
        dist.barrier(group=group)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        for _ in range(args.steps):
            step(arm, part)
        torch.cuda.synchronize()
        result[arm].append((time.perf_counter() - begin) * 1000 / args.steps)
        peak[arm] = max(peak[arm], torch.cuda.max_memory_allocated() / 2**30)
    data = torch.tensor([*result, peak], device="cuda", dtype=torch.float64)
    dist.all_reduce(data, op=dist.ReduceOp.MAX, group=group)
    a, b, peak = data.tolist()
    return dict(
        part=part,
        packed_ms=sum(a) / 2,
        tree_ms=sum(b) / 2,
        wall_ms=[a, b],
        speedup=sum(a) / sum(b),
        peak_gib=peak,
    )


def check_gradients(parameters, reference, group, stats):
    """Zero-violation gate plus streamed elementwise statistics, all untimed.

    SUM replicated grads over CP, but never reduce different expert shards.
    The isclose gate (atol 2e-4 / rtol 4e-2) is unchanged; on top of it every
    parameter and the input gradient feed the GradStatsAccumulator (FP32
    chunks, |delta|/max(|packed|, eps) with eps documented in grad_stats.py).
    """
    failures = []
    norms = {}
    for name, p in parameters:
        grad = p.grad
        if grad is not None and getattr(p, "allreduce", True) and group.size() > 1:
            dist.all_reduce(grad, group=group)
        if name not in reference:
            reference[name] = grad
            continue
        other = reference.pop(name)
        if grad is None or other is None:
            assert grad is other, name
        else:
            failures.append((~torch.isclose(grad, other, atol=2e-4, rtol=4e-2)).sum())
            stats.add(
                name,
                grad,
                other,
                replicated=bool(getattr(p, "allreduce", True)) and group.size() > 1,
            )
            module = ".".join(name.split(".")[:2])
            acc = norms.setdefault(module, [0.0, 0.0])
            flat, base = grad.flatten(), other.flatten()
            for begin in range(0, flat.numel(), 1 << 20):
                block = slice(begin, begin + (1 << 20))
                left = flat[block].float()
                right = base[block].float()
                acc[0] += float((left - right).pow(2).sum())
                acc[1] += float(right.pow(2).sum())
    if failures:
        bad = torch.stack(failures).sum()
        dist.all_reduce(bad, group=group)
        assert bad.item() == 0, f"{bad.item()} parameter gradient elements outside BF16 tolerance"
    return {name: error[0] ** 0.5 / max(error[1] ** 0.5, 1e-30) for name, error in norms.items()}


def run_case(args, pgs, attention, moe, length, share):
    group, rank, cp = pgs.cp, pgs.cp.rank(), pgs.cp.size()
    ident = dict(
        length=length,
        share=share,
        cp=cp,
        ep=pgs.ep.size(),
        experts=args.experts,
        selector=args.selector,
    )
    emit(rank, dict(event="begin", **ident))
    rows = build_rows(GROUP, length, share)
    lengths = [length] * GROUP
    torch.cuda.synchronize()
    begin = time.perf_counter()
    packed = _packed(lengths, lengths, device="cuda")[0]
    packed.cp_group, packed.cp_partition_mode = group, "contiguous"
    torch.cuda.synchronize()
    split = time.perf_counter()
    batch = _batch(rows, cp_size=cp, local_alignment=256)
    n = batch.tree_packed_input_ids.numel()
    # Same preparation helper the real worker uses: prefix batch -> marked
    # PackedSeqParams threaded to the model boundary as packed_seq_params.
    prefix_params = prepare_prefix_attention(batch, torch.empty(n // cp, 1, 0, device="cuda"), 128, group)
    torch.cuda.synchronize()
    prep = torch.tensor([split - begin, time.perf_counter() - split], device="cuda") * 1000
    dist.all_reduce(prep, op=dist.ReduceOp.MAX, group=group)
    addr = restore_flat_to_nested(torch.arange(n, device="cuda"), batch).values()
    p = length * GROUP
    assert addr.numel() == p
    torch.manual_seed(5500 + int(share * 1000))
    x = torch.randn(n, 1, WIDTH, dtype=torch.bfloat16, device="cuda")
    x[batch.real_tokens :].zero_()
    dy = torch.randn(p, 1, WIDTH, dtype=x.dtype, device="cuda") / (p * WIDTH)
    xs = [x[addr.chunk(cp)[rank]].requires_grad_(), x.chunk(cp)[rank].detach().requires_grad_()]
    probes = [
        dy.chunk(cp)[rank].contiguous().float(),
        torch.zeros_like(x, dtype=torch.float32).index_add_(0, addr, dy.float()).chunk(cp)[rank].contiguous(),
    ]
    del dy, x
    # Tree arm drives the marked prefix PackedSeqParams; packed arm the stock
    # packed control. Identical per-sample tokens and hidden values.
    kwargs = [dict(packed_seq_params=packed), dict(packed_seq_params=prefix_params)]
    padding = [
        torch.zeros((1, p // cp), dtype=torch.bool, device="cuda"),
        (torch.arange(n // cp, device="cuda") + rank * (n // cp) >= batch.real_tokens).unsqueeze(0),
    ]
    emit(
        rank,
        dict(
            event="setup",
            real=batch.real_tokens,
            padded=n,
            packed=p,
            setup_ms=prep.tolist(),
            **ident,
        ),
    )
    parameters = [
        (f"{key}.{name}", v) for key, mod in [("attn", attention), ("moe", moe)] for name, v in mod.named_parameters()
    ]
    moe_inputs = []
    routes = []
    reference = {}
    grad_norms = []
    # Separate parameter-only and input-only accumulators: the parameter
    # aggregate must never include the input gradient (or vice versa).
    param_stats = GradStatsAccumulator()
    io_stats = GradStatsAccumulator()

    def step(arm, part, check=False):
        attention.zero_grad(set_to_none=True)
        moe.zero_grad(set_to_none=True)
        xs[arm].grad = None
        if part != "moe":
            state = CSA2State()
            out = attention(xs[arm], None, csa2_state=state, **kwargs[arm])[0]
            residual = xs[arm] + out
        else:
            residual = moe_inputs[arm]
            residual.grad = None
        if part != "attention":
            if check:
                moe_inputs.append(residual.detach().requires_grad_())
            normalized = F.rms_norm(residual, (WIDTH,), eps=1e-6)
            out = residual + moe(normalized, padding_mask=padding[arm])[0]
        else:
            out = residual
        loss = (out.float() * probes[arm]).sum()
        loss.backward()
        if not check:
            return
        assert state.fused_indices is not None and state.fused_topk_length is not None
        ids = state.global_indices
        starts = state.compressed_layout.source_indices[ids.clamp_min(0).long(), 0]
        if not arm:
            starts = addr[starts]
        starts = gather(starts.masked_fill(ids < 0, -1).sort(-1).values.int(), group)
        total = loss.detach().clone()
        dist.all_reduce(total, group=group)
        grad_norms.append(check_gradients(parameters, reference, group, param_stats))
        return (
            gather(out.detach(), group),
            total,
            gather(xs[arm].grad, group),
            starts,
            gather(routes.pop(), group),
        )

    def install_capture():
        """Stash each fused selection's exact projections without altering them."""
        holder = []
        indexer = attention.core_attention.indexer
        original = indexer._fused_topk
        # The patched prefix path looks the tree-arm selection up on the
        # fused_indexer module at call time, so a post-patch wrap intercepts it.
        original_prefix = fused_indexer.fused_prefix_topk

        def packed(inputs):
            result = original(inputs)
            holder.append(
                SimpleNamespace(
                    q=inputs.q.detach(),
                    k=inputs.k.detach(),
                    weights=inputs.weights.detach(),
                    starts=inputs.starts,
                    visible=inputs.visible,
                    compressed_layout=inputs.compressed_layout,
                    result=result.detach(),
                )
            )
            return result

        def prefix(q, k, weights, layout, topk):
            holder.append(SimpleNamespace(q=q.detach(), k=k.detach(), weights=weights.detach()))
            return original_prefix(q, k, weights, layout, topk)

        indexer._fused_topk = packed
        fused_indexer.fused_prefix_topk = prefix

        def release():
            indexer._fused_topk = original
            fused_indexer.fused_prefix_topk = original_prefix

        return holder, release

    def verify():
        def capture(m, a, o):
            routes.append(o[1].detach().clone())

        holder, release = install_capture()
        hook = moe.router.register_forward_hook(capture)
        try:
            y, loss_p, dx, idx, experts = step(0, "combined", True)
            y2, loss_t, dx2, idx2, experts2 = step(1, "combined", True)
        finally:
            hook.remove()
        assert not reference and len(moe_inputs) == 2 and len(holder) == 2
        mismatch = (idx2[addr] != idx).any(1)
        wrong = int(mismatch.sum())
        wrong_routes = int((experts2[addr] != experts).any(1).sum())
        emit(
            rank,
            dict(
                event="parity",
                wrong_topk=wrong,
                wrong_routes=wrong_routes,
                output_max=float((y2[addr] - y).abs().max()),
                loss_abs=float((loss_t - loss_p).abs()),
                grad_rel_errors=grad_norms[-1] if grad_norms else None,
                **ident,
            ),
        )
        positions = mismatch.nonzero().flatten().tolist()
        try:
            projection_probe(holder[0], holder[1], positions)
            if positions:
                mismatch_detail(positions, idx, idx2)
                tie_margins(holder[0], positions)
            matched, vs_cudnn, cudnn_mapped = matched_packed_selection(holder[0])
            repeats, repeat_diag = repeat_selections(holder)
            stability = selection_stability(idx, idx2, repeats)
            emit(
                rank,
                dict(
                    event="selection_diag",
                    triton_vs_cudnn=int((matched != idx).any(1).sum()),
                    triton_vs_cudnn_local=vs_cudnn,
                    triton_vs_tree=int((matched != idx2[addr]).any(1).sum()),
                    cudnn_mapped_vs_idx=int((cudnn_mapped != idx).any(1).sum()),
                    cudnn_mapped_vs_matched=int((cudnn_mapped != matched).any(1).sum()),
                    repeat_diag=repeat_diag,
                    stability=stability,
                    **ident,
                ),
            )
        finally:
            release()
        assert wrong == 0 and wrong_routes == 0
        assert all(entry["repeat_diff"] == 0 for entry in stability), stability
        assert grad_norms[-1] and max(grad_norms[-1].values()) < 0.5, grad_norms[-1]
        torch.testing.assert_close(loss_t, loss_p, atol=3e-6, rtol=3e-5)
        torch.testing.assert_close(y2[addr], y, atol=2e-2, rtol=3e-2)
        expected = torch.zeros_like(dx2, dtype=torch.float32).index_add_(0, addr, dx.float())
        torch.testing.assert_close(dx2, expected.bfloat16(), atol=2e-4, rtol=4e-2)
        # Input gradient, separately from the parameters, fed from the exact
        # tensors the gate above already built (no extra large copies): both
        # sides are full gathered copies, identical on every CP rank, so the
        # accumulator counts them once (replicated aggregation). Only the
        # real rows are counted — alignment padding is storage-only.
        real = int(batch.real_tokens)
        io_stats.add("input", dx2[:real].float(), expected[:real].float(), replicated=True)
        # The adapter's restore round-trip: per-reader expansion of the tree
        # arm's output must reproduce the packed arm's per-sample rows.
        restored = restore_prefix_output(y2.squeeze(1), batch).values()
        torch.testing.assert_close(restored, y.squeeze(1), atol=2e-2, rtol=3e-2)
        # Forward stats on ALL restored rows, through the same accumulator
        # (restored is already materialized for the gate above; the
        # accumulator streams it in FP32 chunks, no extra copies).
        io_stats.add("forward_output", restored, y.squeeze(1), replicated=True)
        # Elementwise gradient/forward statistics, reduced once after every
        # add, from SEPARATE accumulators so the parameter aggregate never
        # includes the input (or forward) rows. Both global counts are
        # emitted; no per-parameter JSON line.
        params = param_stats.reduce(group)
        io = io_stats.reduce(group)

        def global_of(report):
            g = report["_global"]
            return {**g, "semantics": g["semantics"]}

        params_global = global_of(params)
        io_global = global_of(io)
        param_names = [k for k in params if not k.startswith("_")]
        argmax_abs = max(param_names, key=lambda k: params[k]["abs_max"]) if param_names else None
        argmax_rel = max(param_names, key=lambda k: params[k]["rel_max"]) if param_names else None
        emit(
            rank,
            dict(
                event="grad_stats_parameters",
                aggregate=params_global,
                count=params_global["count"],
                argmax_abs_module=argmax_abs,
                argmax_rel_module=argmax_rel,
                **ident,
            ),
        )
        emit(
            rank,
            dict(
                event="grad_stats_input",
                input=dict(real_rows=real, **io["input"]),
                forward_output=io["forward_output"],
                aggregate_count=io_global["count"],
                **ident,
            ),
        )
        assert moe.router.weight.grad is not None and moe.router.weight.grad.abs().sum() > 0
        for module in (moe.experts, moe.shared_experts):
            assert any(param.grad is not None for param in module.parameters())
        emit(rank, dict(event="correct", **ident))

    def mismatch_detail(positions, idx, idx2):
        """Locate each mismatching query row without touching any gate."""
        local = p // cp
        shared = int(share * length)
        rows = []
        for q in positions[:8]:
            packed_set = set(idx[q].tolist())
            tree_set = set(idx2[addr[q]].tolist())
            rows.append(
                dict(
                    position=q,
                    sequence=q // length,
                    offset=q % length,
                    shared=q % length < shared,
                    local_row=q % local,
                    local_row_ge_limit=q % local >= FUSED_INDEXER_MAX_SAFE_ROWS,
                    packed_only=sorted(packed_set - tree_set),
                    tree_only=sorted(tree_set - packed_set),
                )
            )
        emit(
            rank,
            dict(
                event="mismatch_detail",
                limit=FUSED_INDEXER_MAX_SAFE_ROWS,
                local_rows=local,
                mismatch_count=len(positions),
                mismatch_ge_limit=sum(q % local >= FUSED_INDEXER_MAX_SAFE_ROWS for q in positions),
                rows=rows,
                **ident,
            ),
        )

    def projection_probe(packed_cap, tree_cap, positions):
        """Bit-compare both arms' indexer projections at sample query rows."""
        local_packed, local_tree = p // cp, n // cp
        shared = int(share * length)
        sample = [q for q in positions if q % length < shared][:8]
        sample += [o for o in range(64, min(shared, 16384), 1024)][:16]
        rows = []
        for q in sample:
            packed_row = q % local_packed if q // local_packed == rank else None
            tree_row = int(addr[q]) % local_tree if int(addr[q]) // local_tree == rank else None
            if packed_row is None or tree_row is None:
                continue
            entry = dict(position=q, packed_row=packed_row, tree_row=tree_row)
            for name in ("q", "weights"):
                left = getattr(packed_cap, name)[packed_row].float()
                right = getattr(tree_cap, name)[tree_row].float()
                entry[f"{name}_equal"] = bool(torch.equal(left, right))
                entry[f"{name}_max_diff"] = float((left - right).abs().max())
            # Shared-prefix keys line up: packed sequence-local key i vs tree key i.
            start = int(packed_cap.starts[packed_row])
            count = min(int(packed_cap.visible[packed_row]), 512, tree_cap.k.shape[0])
            if count:
                left = packed_cap.k[start : start + count].float()
                right = tree_cap.k[:count].float()
                entry["k_equal"] = bool(torch.equal(left, right))
                entry["k_max_diff"] = float((left - right).abs().max())
            rows.append(entry)
        emit(
            rank,
            dict(
                event="projection_probe",
                probed=len(rows),
                q_equal=sum(bool(row.get("q_equal")) for row in rows),
                w_equal=sum(bool(row.get("weights_equal")) for row in rows),
                k_equal=sum(bool(row.get("k_equal")) for row in rows),
                rows=rows[:12],
                **ident,
            ),
        )

    def score_rows(captured, rows, topk):
        """Score selected query rows with the tree arm's Triton tiles (mode 0)."""
        import triton

        starts = captured.starts[rows]
        visible = captured.visible[rows]
        width = max(int(visible.max()), topk + 8)
        return _score_chunk(
            captured.q[rows],
            captured.k,
            captured.weights[rows],
            starts,
            visible,
            starts,
            visible,
            width=width,
            stride=triton.cdiv(width, 8) * 8,
            mode=0,
            block_size=1,
            selection=True,
        )

    def tie_margins(captured, positions):
        """Measure the top-k boundary margin at mismatching query rows."""
        local = p // cp
        topk = attention.core_attention.indexer.topk
        owned = sorted({q for q in positions if q // local == rank})[:8]
        margins = []
        if owned:
            rows = torch.tensor([q % local for q in owned], device="cuda")
            scores = score_rows(captured, rows, topk).sort(-1, descending=True).values
            for i, position in enumerate(owned):
                edge = min(topk, int(captured.visible[rows[i]])) - 1
                top = float(scores[i, edge])
                margins.append(
                    dict(
                        position=position,
                        local_row=int(rows[i]),
                        boundary_gap=float(top - scores[i, edge + 1]),
                        relative=(float(top) - float(scores[i, edge + 1])) / max(abs(float(scores[i, 0])), 1e-30),
                    )
                )
        encoded = torch.zeros(1 + 8 * 4, device="cuda", dtype=torch.float64)
        encoded[0] = len(margins)
        for i, margin in enumerate(margins):
            encoded[4 * i + 1 : 4 * i + 5] = torch.tensor(
                [
                    margin["position"],
                    margin["local_row"],
                    margin["boundary_gap"],
                    margin["relative"],
                ],
                device="cuda",
                dtype=torch.float64,
            )
        gathered = torch.empty((group.size(), encoded.numel()), device="cuda", dtype=torch.float64)
        dist.all_gather_into_tensor(gathered, encoded, group=group)
        rows = []
        for chunk in gathered.tolist():
            for i in range(int(chunk[0])):
                position, local_row, gap, relative = chunk[4 * i + 1 : 4 * i + 5]
                rows.append(
                    dict(
                        position=int(position),
                        local_row=int(local_row),
                        boundary_gap=gap,
                        relative=relative,
                    )
                )
        emit(rank, dict(event="tie_margins", rows=rows, topk=topk, **ident))

    def matched_packed_selection(captured):
        """Re-select the packed arm with the tree arm's Triton tiles and radix.

        Mode 0 scores each query row's true packed [start, start+visible) key
        span with the same tiles and stable radix Top-K as the fused prefix
        path. Diagnostics only: the stock cuDNN selection stays what is timed.
        """
        import triton

        q, k, weights = captured.q, captured.k, captured.weights
        starts, visible = captured.starts, captured.visible
        topk = min(attention.core_attention.indexer.topk, k.shape[0])
        width = max(int(visible.max()), topk)
        stride = triton.cdiv(width, 8) * 8
        result = torch.full((q.shape[0], topk), -1, dtype=torch.int32, device=q.device)
        chunk = max(1, _SCORE_CHUNK_MAX_BYTES // (stride * 4))
        for begin in range(0, q.shape[0], chunk):
            sl = slice(begin, min(begin + chunk, q.shape[0]))
            scores = _score_chunk(
                q[sl],
                k,
                weights[sl],
                starts[sl],
                visible[sl],
                starts[sl],
                visible[sl],
                width=width,
                stride=stride,
                mode=0,
                block_size=1,
                selection=True,
            )
            slots, _ = select_compact_positions(scores, visible[sl], topk)
            picked = starts[sl, None] + slots.clamp_min(0)
            result[sl] = picked.masked_fill(slots < 0, -1).int()
        assert result.shape == captured.result.shape, (result.shape, captured.result.shape)
        counts = torch.tensor([(result != captured.result).any(1).sum()], device="cuda", dtype=torch.int64)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=group)
        vs_cudnn = int(counts.item())
        sources = captured.compressed_layout.source_indices[result.clamp_min(0).long(), 0]
        aligned = addr[sources].masked_fill(result < 0, -1).sort(-1).values.int()
        # Control mapping of the captured cuDNN result through this same code,
        # isolating any divergence between the check path and the capture.
        captured_sources = captured.compressed_layout.source_indices[captured.result.clamp_min(0).long(), 0]
        captured_aligned = addr[captured_sources].masked_fill(captured.result < 0, -1).sort(-1).values.int()
        return gather(aligned, group), vs_cudnn, gather(captured_aligned, group)

    def repeat_selections(holder):
        """Re-run both arms once more to probe fused-call process-history stability."""
        repeats = []
        diag = []
        for arm in (0, 1):
            state = CSA2State()
            with torch.no_grad():
                attention(xs[arm], None, csa2_state=state, **kwargs[arm])
            ids = state.global_indices
            if not arm:
                captured = holder[-1]
                diag.append(
                    dict(
                        ids_vs_captured=int((ids != captured.result).any(1).sum()),
                        layout_identity=state.compressed_layout is captured.compressed_layout,
                        source_indices_equal=torch.equal(
                            state.compressed_layout.source_indices,
                            captured.compressed_layout.source_indices,
                        ),
                    )
                )
            starts = state.compressed_layout.source_indices[ids.clamp_min(0).long(), 0]
            if not arm:
                starts = addr[starts]
            repeats.append(gather(starts.masked_fill(ids < 0, -1).sort(-1).values.int(), group))
        return repeats, diag

    def selection_stability(idx, idx2, repeats):
        """Split first-call versus repeat-call selection diffs by the safe row limit."""
        stability = []
        for arm, (first, again, total, local) in enumerate(
            zip((idx, idx2), repeats, (p, n), (p // cp, n // cp), strict=True)
        ):
            diff = (again != first).any(1)
            rows = torch.arange(total, device=diff.device) % local
            above = rows >= FUSED_INDEXER_MAX_SAFE_ROWS
            stability.append(
                dict(
                    arm=arm,
                    local_rows=local,
                    rows_ge_limit=int(above.sum()),
                    repeat_diff=int(diff.sum()),
                    repeat_diff_ge_limit=int((diff & above).sum()),
                    repeat_diff_lt_limit=int((diff & ~above).sum()),
                    sample=[
                        dict(position=int(q), local_row=int(q % local)) for q in diff.nonzero().flatten()[:8].tolist()
                    ],
                )
            )
        return stability

    stock_fused_topk = None
    if args.selector == "matched-fused-tiles":
        indexer = attention.core_attention.indexer
        stock_fused_topk = indexer._fused_topk
        control = _CountedMatchedTopk()
        indexer._fused_topk = partial(control, indexer)
    try:
        verify()
        if args.check_only:
            return
        for part in ("combined", "attention", "moe"):
            timing = timed_blocks(step, part, args, group)
            emit(rank, dict(event="timing", **ident, **timing))
    finally:
        if stock_fused_topk is not None:
            attention.core_attention.indexer._fused_topk = stock_fused_topk
        # Scoped to the matched-tiles control ONLY: the stock selector runs
        # the untouched cuDNN path, so nothing was intercepted by design.
        if args.selector == "matched-fused-tiles":
            assert _CountedMatchedTopk.calls > 0, "matched-fused-tiles control never ran"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=lambda x: list(map(int, x.split(","))), default="10000")
    parser.add_argument("--shares", type=lambda x: list(map(float, x.split(","))), default="0.3")
    parser.add_argument("--experts", type=int, default=384)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--selector",
        choices=("best-stock-fused", "matched-fused-tiles"),
        default="matched-fused-tiles",
    )
    args = parser.parse_args()
    size = int(os.environ["WORLD_SIZE"])
    assert size in (1, 2) and args.steps > 0 and args.warmup > 0
    Utils.initialize_model_parallel(context_parallel_size=size, expert_model_parallel_size=size)
    model_parallel_cuda_manual_seed(1337)
    pgs = ProcessGroupCollection.use_mpu_process_groups()
    try:
        # Apply the migrated DSv4.1 prefix-tree patch exactly as the verl
        # worker does at engine init; a failed patch is a hard error.
        apply_dsv41_prefix_tree_patch()
        attention, moe = build_models(pgs, args.experts)
        emit(
            pgs.cp.rank(),
            dict(
                event="config",
                batch=GROUP,
                width=WIDTH,
                ffn=FFN,
                topk=TOP,
                model=type(attention.core_attention).__name__,
                experts_class=type(moe.experts).__name__,
                dispatcher=type(moe.token_dispatcher).__name__,
                cp=size,
                ep=pgs.ep.size(),
                gpu=torch.cuda.get_device_name(),
                versions=library_versions(),
                provenance={
                    "stock": ms.provenance(_MEGATRON_ROOT),
                    "adapter": adapter_provenance(),
                },
                recorded_reference=RECORDED,
                **vars(args),
            ),
        )
        for length in args.lengths:
            for share in args.shares:
                attention.zero_grad(set_to_none=True)
                moe.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                try:
                    run_case(args, pgs, attention, moe, length, share)
                except torch.cuda.OutOfMemoryError as exc:
                    print("GRPO_OOM", length, share, str(exc)[:300], flush=True)
                    raise
    finally:
        Utils.destroy_model_parallel()


if __name__ == "__main__":
    main()
