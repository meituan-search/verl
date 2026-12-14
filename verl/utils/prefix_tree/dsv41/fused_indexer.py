# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Modifications Copyright 2025 Meituan Ltd. and/or its affiliates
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
"""Prefix-path (mode 4) CSA2 selection and reader-weighted fused supervision.

Triton kernels cannot be monkey-patched, so the stock CSA2 indexer kernels that
need the prefix path (``_key_ids`` mode 4 addressing and the
``multiplicity``-weighted loss reduction) are mirrored here as verl-owned
copies, pinned to stock Megatron ``a944e4fc873c``. Everything else — scoring
for modes 0-3, candidate selection, radix Top-K and the cuDNN FlashMLA sparse
attention — is reused from the stock installation. ``score_chunk`` is the
benchmark-facing mapping onto the stock ``_score_chunk``: identical signature
and tile geometry, plus mode 4 for prefix batches. Selector control mirrors
the prototype: the fused prefix selector runs only when the CSA2 indexer uses
fused kernels with BF16 projections and neither scores nor candidates are
requested back; otherwise the patched reference path selects from dense
ancestry-masked scores with the stock stable selector.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAVE_TRITON = False

# Mirrors the stock csa2_indexer chunking constants.
_QUERY_CHUNK_SIZE = 128
SCORE_CHUNK_MAX_BYTES = 32 * 1024 * 1024


def _stock():
    """Return the stock CSA2 indexer module (imported lazily, CPU-safe)."""
    from megatron.core.transformer.experimental_attention_variant.csa_utils import csa2_indexer

    return csa2_indexer


def _chunk_rows(width: int) -> int:
    # A loss chunk has scores, teacher mass, and (in backward) score gradients.
    return min(_QUERY_CHUNK_SIZE, max(1, SCORE_CHUNK_MAX_BYTES // (max(width, 1) * 12)))


if HAVE_TRITON:

    @triton.jit
    def _key_ids(
        ids,
        counts,
        starts,
        visible,
        row,
        cols,
        WIDTH: tl.constexpr,
        ID_WIDTH: tl.constexpr,
        MODE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Modes: 0 causal, 1 local blocks, 2/3 physical/local Top-K, 4 prefix path."""
        start, length = tl.load(starts + row), tl.load(visible + row)
        if MODE == 4:
            # start is the span owning this query. The table is per span; load
            # only completed groups, never score siblings or pad to global width.
            valid = (cols < WIDTH) & (cols < length)
            physical = tl.load(ids + start * ID_WIDTH + cols, valid, other=0)
        elif MODE == 1:
            slots = cols // BLOCK_SIZE
            count = tl.load(counts + row)
            block = tl.load(
                ids + row * ID_WIDTH + slots, (cols < WIDTH) & (slots < count), other=-1
            )
            local = block * BLOCK_SIZE + cols % BLOCK_SIZE
            valid = (cols < WIDTH) & (slots < count) & (block >= 0)
            valid = valid & (local < length)
            physical = start + local
        elif MODE == 2 or MODE == 3:
            physical = tl.load(ids + row * ID_WIDTH + cols, cols < WIDTH, other=-1)
            if MODE == 3:
                physical += start
            valid = (cols < WIDTH) & (physical >= start) & (physical < start + length)
        else:
            physical = start + cols
            valid = (cols < WIDTH) & (cols < length)
        return physical, valid

    @triton.jit
    def _score_kernel(
        q,
        k,
        weights,
        q_scale,
        k_scale,
        ids,
        counts,
        starts,
        visible,
        scores,
        Q_SCALE_STRIDE: tl.constexpr,
        K_SCALE_STRIDE: tl.constexpr,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        STRIDE: tl.constexpr,
        WIDTH: tl.constexpr,
        ID_WIDTH: tl.constexpr,
        MODE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        MXFP8: tl.constexpr,
        SCALE: tl.constexpr,
        ROUND_WEIGHTS: tl.constexpr,
        TILE_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.program_id(1) * TILE_K + tl.arange(0, TILE_K)
        keys, valid = _key_ids(
            ids, counts, starts, visible, row, cols, WIDTH, ID_WIDTH, MODE, BLOCK_SIZE
        )
        h, d = tl.arange(0, HEADS), tl.arange(0, DIM)
        qv = tl.load(
            q + (row * HEADS + h[:, None]) * DIM + d[None, :], h[:, None] < HEADS, other=0.0
        )
        kv = tl.load(k + keys[None, :] * DIM + d[:, None], valid[None, :], other=0.0)
        if MXFP8:
            groups = tl.arange(0, DIM // 32)
            qs = tl.load(
                q_scale + (row * HEADS + h[:, None]) * Q_SCALE_STRIDE + groups[None, :],
                h[:, None] < HEADS,
                other=127,
            )
            ks = tl.load(
                k_scale + keys[:, None] * K_SCALE_STRIDE + groups[None, :],
                valid[:, None],
                other=127,
            )
            # Triton's SM100 scaled MMA lowering requires M >= 128. Use the
            # candidate-key axis as M and real H32/H64 as N, then transpose.
            # This avoids padding Q or silently emulating MXFP8 through BF16.
            dots = tl.trans(tl.dot_scaled(tl.trans(kv), ks, "e4m3", tl.trans(qv), qs, "e4m3"))
        else:
            dots = tl.dot(qv, kv)
        w = tl.load(weights + row * HEADS + h, h < HEADS, other=0.0).to(tl.float32) * SCALE
        if ROUND_WEIGHTS:
            w = w.to(tl.bfloat16).to(tl.float32)
        result = tl.sum(tl.maximum(dots, 0.0) * w[:, None], 0)
        tl.store(
            scores + row * STRIDE + cols, tl.where(valid, result, -float("inf")), cols < STRIDE
        )

    @triton.jit
    def _teacher_lse_kernel(
        q,
        k,
        non_compressed_lse,
        ids,
        counts,
        starts,
        visible,
        lse,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        WIDTH: tl.constexpr,
        ID_WIDTH: tl.constexpr,
        MODE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SCALE: tl.constexpr,
        TILE_H: tl.constexpr,
        TILE_K: tl.constexpr,
    ):
        # This launch spans the full flattened batch, before loss query chunking.
        row = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1) * TILE_H + tl.arange(0, TILE_H)
        d = tl.arange(0, DIM)
        qv = tl.load(q + (row * HEADS + h[:, None]) * DIM + d[None, :], h[:, None] < HEADS, other=0)
        maximum = tl.load(non_compressed_lse + row * HEADS + h, h < HEADS, other=-float("inf"))
        denom = tl.where(maximum > -float("inf"), 1.0, 0.0)
        for start in range(0, tl.cdiv(WIDTH, TILE_K)):
            cols = start * TILE_K + tl.arange(0, TILE_K)
            keys, valid = _key_ids(
                ids, counts, starts, visible, row, cols, WIDTH, ID_WIDTH, MODE, BLOCK_SIZE
            )
            kv = tl.load(k + keys[None, :].to(tl.int64) * DIM + d[:, None], valid[None, :], other=0)
            logits = tl.where(valid[None, :], tl.dot(qv, kv) * SCALE, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(logits, 1))
            old_scale = tl.where(maximum > -float("inf"), tl.exp(maximum - new_max), 0.0)
            denom = denom * old_scale + tl.sum(
                tl.where(valid[None, :], tl.exp(logits - new_max[:, None]), 0.0), 1
            )
            maximum = new_max
        tl.store(
            lse + row * HEADS + h,
            tl.where(denom > 0, maximum + tl.log(denom), -float("inf")),
            h < HEADS,
        )

    @triton.jit
    def _teacher_target_kernel(
        q,
        k,
        lse,
        ids,
        counts,
        starts,
        visible,
        target,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        STRIDE: tl.constexpr,
        WIDTH: tl.constexpr,
        ID_WIDTH: tl.constexpr,
        MODE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SCALE: tl.constexpr,
        TILE_H: tl.constexpr,
        TILE_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.program_id(1) * TILE_K + tl.arange(0, TILE_K)
        keys, valid = _key_ids(
            ids, counts, starts, visible, row, cols, WIDTH, ID_WIDTH, MODE, BLOCK_SIZE
        )
        d = tl.arange(0, DIM)
        kv = tl.load(k + keys[None, :] * DIM + d[:, None], valid[None, :], other=0)
        result = tl.full((TILE_K,), 0.0, tl.float32)
        for head_start in range(0, tl.cdiv(HEADS, TILE_H)):
            h = head_start * TILE_H + tl.arange(0, TILE_H)
            qv = tl.load(
                q + (row * HEADS + h[:, None]) * DIM + d[None, :], h[:, None] < HEADS, other=0
            )
            denom = tl.load(lse + row * HEADS + h, h < HEADS, other=0.0)
            probs = tl.exp(tl.dot(qv, kv) * SCALE - denom[:, None])
            result += tl.sum(tl.where((h[:, None] < HEADS) & valid[None, :], probs, 0.0), 0)
        tl.store(target + row * STRIDE + cols, result, cols < STRIDE)

    @triton.jit
    def _loss_kernel(
        scores,
        target,
        stats,
        losses,
        divisor,
        multiplicity,
        STRIDE: tl.constexpr,
        COEFFICIENT: tl.constexpr,
        TILE: tl.constexpr,
    ):
        """Stable log-softmax and the same unclamped-target KL as native DSA."""
        row = tl.program_id(0)
        offsets = tl.arange(0, TILE)
        maximum = tl.full((), -float("inf"), tl.float32)
        denom, mass = tl.full((), 0.0, tl.float32), tl.full((), 0.0, tl.float32)
        for start in range(0, tl.cdiv(STRIDE, TILE)):
            cols = start * TILE + offsets
            score = tl.load(scores + row * STRIDE + cols, cols < STRIDE, other=-float("inf"))
            valid = score > -float("inf")
            next_max = tl.maximum(maximum, tl.max(score, 0))
            denom = denom * tl.where(maximum > -float("inf"), tl.exp(maximum - next_max), 0.0)
            denom += tl.sum(tl.where(valid, tl.exp(score - next_max), 0.0), 0)
            mass += tl.sum(tl.load(target + row * STRIDE + cols, cols < STRIDE, other=0.0), 0)
            maximum = next_max
        logsum = tl.where(denom > 0, maximum + tl.log(denom), 0.0)
        safe_mass = tl.maximum(mass, 1.1754943508222875e-38)
        loss = tl.full((), 0.0, tl.float32)
        for start in range(0, tl.cdiv(STRIDE, TILE)):
            cols = start * TILE + offsets
            score = tl.load(scores + row * STRIDE + cols, cols < STRIDE, other=-float("inf"))
            t = tl.load(target + row * STRIDE + cols, cols < STRIDE, other=0.0) / safe_mass
            term = t * (tl.log(tl.maximum(t, 1.0e-10)) - (score - logsum))
            loss += tl.sum(tl.where(score > -float("inf"), term, 0.0), 0)
        tl.store(stats + row * 3, logsum)
        tl.store(stats + row * 3 + 1, safe_mass)
        tl.store(stats + row * 3 + 2, mass / safe_mass)
        if multiplicity is not None:
            loss *= tl.load(multiplicity + row).to(tl.float32)
        tl.store(losses + row, loss * COEFFICIENT / tl.maximum(tl.load(divisor), 1.0))

    @triton.jit
    def _loss_grad_kernel(
        scores,
        target,
        stats,
        divisor,
        grad_loss,
        grad_scores,
        multiplicity,
        STRIDE: tl.constexpr,
        COEFFICIENT: tl.constexpr,
        TILE: tl.constexpr,
    ):
        row, cols = tl.program_id(0), tl.program_id(1) * TILE + tl.arange(0, TILE)
        score = tl.load(scores + row * STRIDE + cols, cols < STRIDE, other=-float("inf"))
        t = tl.load(target + row * STRIDE + cols, cols < STRIDE, other=0.0)
        logsum, mass = tl.load(stats + row * 3), tl.load(stats + row * 3 + 1)
        target_sum = tl.load(stats + row * 3 + 2)
        scale = COEFFICIENT * tl.load(grad_loss) / tl.maximum(tl.load(divisor), 1.0)
        if multiplicity is not None:
            scale *= tl.load(multiplicity + row).to(tl.float32)
        grad = (tl.exp(score - logsum) * target_sum - t / mass) * scale
        tl.store(grad_scores + row * STRIDE + cols, grad, cols < STRIDE)

    @triton.jit
    def _score_backward_kernel(
        q,
        k,
        weights,
        ids,
        counts,
        starts,
        visible,
        grad_scores,
        dq,
        dk,
        dw,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        STRIDE: tl.constexpr,
        WIDTH: tl.constexpr,
        ID_WIDTH: tl.constexpr,
        MODE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SCALE: tl.constexpr,
        TILE_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.program_id(1) * TILE_K + tl.arange(0, TILE_K)
        keys, valid = _key_ids(
            ids, counts, starts, visible, row, cols, WIDTH, ID_WIDTH, MODE, BLOCK_SIZE
        )
        h, d = tl.arange(0, HEADS), tl.arange(0, DIM)
        qv = tl.load(q + (row * HEADS + h[:, None]) * DIM + d[None, :])
        kv = tl.load(k + keys[None, :] * DIM + d[:, None], valid[None, :], other=0)
        dots = tl.dot(qv, kv)
        ds = tl.load(grad_scores + row * STRIDE + cols, valid, other=0.0)
        w = tl.load(weights + row * HEADS + h).to(tl.float32) * SCALE
        ddot = tl.where(dots > 0.0, w[:, None] * ds[None, :], 0.0)
        # Keep score derivatives and repeated K contributions in FP32. Casting
        # ddot to BF16 would change the auxiliary objective's backward math.
        grad_q = tl.dot(ddot, tl.trans(kv).to(tl.float32), input_precision="tf32x3")
        grad_k = tl.dot(tl.trans(ddot), qv.to(tl.float32), input_precision="tf32x3")
        grad_w = tl.sum(tl.maximum(dots, 0.0) * ds[None, :], 1) * SCALE
        tl.atomic_add(dq + (row * HEADS + h[:, None]) * DIM + d[None, :], grad_q, sem="relaxed")
        tl.atomic_add(dk + keys[:, None] * DIM + d[None, :], grad_k, valid[:, None], sem="relaxed")
        tl.atomic_add(dw + row * HEADS + h, grad_w, sem="relaxed")


def score_chunk(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    ids: Tensor,
    counts: Tensor,
    starts: Tensor,
    visible: Tensor,
    *,
    width: int,
    stride: int,
    mode: int,
    block_size: int,
    selection: bool = False,
    q_scale: Tensor | None = None,
    k_scale: Tensor | None = None,
) -> Tensor:
    """Stock ``_score_chunk`` mapping: identical signature, plus mode 4 (prefix path).

    Modes 0-3 delegate to the stock kernel untouched; mode 4 addresses physical
    groups through the per-span path table.
    """
    stock = _stock()
    if mode != 4:
        return stock._score_chunk(
            q,
            k,
            weights,
            ids,
            counts,
            starts,
            visible,
            width=width,
            stride=stride,
            mode=mode,
            block_size=block_size,
            selection=selection,
            q_scale=q_scale,
            k_scale=k_scale,
        )
    if not HAVE_TRITON:
        raise RuntimeError("Prefix CSA2 scoring requires CUDA and Triton")
    if q_scale is not None or k_scale is not None:
        raise ValueError("Prefix CSA2 scoring does not use MXFP8 scales")
    scores = torch.empty((q.shape[0], stride), dtype=torch.float32, device=q.device)
    _score_kernel[(q.shape[0], triton.cdiv(stride, 64))](
        q,
        k,
        weights,
        None,
        None,
        ids,
        counts,
        starts,
        visible,
        scores,
        0,
        0,
        q.shape[-2],
        q.shape[-1],
        stride,
        width,
        ids.shape[-1],
        mode,
        block_size,
        False,
        q.shape[-1] ** -0.5 * q.shape[-2] ** -0.5,
        selection,
        64,
    )
    return scores


@torch.no_grad()
def fused_prefix_topk(
    q: Tensor, k: Tensor, weights: Tensor, layout, topk: int
) -> Tensor:
    """Run stock BF16 score tiles and stable radix selection in path coordinates."""
    prefix = layout.prefix
    paths, owners = prefix.path_groups, prefix.span_ids
    rows, width = q.size(0), paths.size(1)
    topk = min(topk, k.size(0))
    if rows == 0 or width == 0 or topk == 0:
        return q.new_full((rows, topk), -1, dtype=torch.int32)
    if not HAVE_TRITON or not q.is_cuda or q.dtype != torch.bfloat16:
        raise ValueError('Prefix fused selection requires CUDA, Triton and BF16 projections')
    select_compact_positions = _stock().select_compact_positions
    stride = triton.cdiv(max(width, topk), 8) * 8
    visible = prefix.visible.int()
    q, k, weights = q.contiguous(), k.contiguous(), weights.contiguous()
    result = torch.empty((rows, topk), dtype=torch.int32, device=q.device)
    # Bound temporary storage but avoid a host launch loop for ordinary microbatches.
    step = max(1, SCORE_CHUNK_MAX_BYTES // (stride * 4))
    for begin in range(0, rows, step):
        sl = slice(begin, min(begin + step, rows))
        scores = score_chunk(
            q[sl],
            k,
            weights[sl],
            paths,
            visible[sl],
            owners[sl],
            visible[sl],
            width=width,
            stride=stride,
            mode=4,
            block_size=1,
            selection=True,
        )
        slots, _ = select_compact_positions(scores, visible[sl], topk)
        selected = paths[owners[sl, None], slots.clamp_min(0)]
        result[sl] = selected.masked_fill(slots < 0, -1)
    return result


def _target_chunk(
    q: Tensor,
    k: Tensor,
    lse: Tensor,
    ids: Tensor,
    counts: Tensor,
    starts: Tensor,
    visible: Tensor,
    *,
    width: int,
    stride: int,
    mode: int,
    block_size: int,
    scale: float,
) -> Tensor:
    target = torch.empty((q.shape[0], stride), dtype=torch.float32, device=q.device)
    _teacher_target_kernel[(q.shape[0], triton.cdiv(stride, 64))](
        q,
        k,
        lse,
        ids,
        counts,
        starts,
        visible,
        target,
        q.shape[1],
        q.shape[2],
        stride,
        width,
        ids.shape[-1],
        mode,
        block_size,
        scale,
        32,
        64,
        num_stages=1,
    )
    return target


def _precompute_dsv41_indexer_loss(
    q,
    k,
    weights,
    teacher_q,
    teacher_k,
    lse,
    ids,
    counts,
    starts,
    visible,
    divisor,
    options,
    *,
    full_lse=False,
    multiplicity=None,
):
    """Consume each score/target tile once for KL and unit-loss gradients.

    Stock ``_precompute_indexer_loss`` copy (pinned at ``a944e4fc873c``) with the
    two prefix changes: mode 4 key tables are indexed by the global span id, and
    each row's loss and gradient are scaled by its reader multiplicity.
    """
    width, mode, block_size, scale, coefficient = options
    stride = triton.cdiv(width, 8) * 8
    rows = q.shape[0]
    if rows == 0 or k.shape[0] == 0 or width == 0:
        return q.new_zeros((), dtype=torch.float32), tuple(
            torch.zeros_like(t) for t in (q, k, weights)
        )
    if not full_lse:
        full = torch.empty_like(lse)
        _teacher_lse_kernel[(rows, triton.cdiv(teacher_q.shape[1], 16))](
            teacher_q,
            teacher_k,
            lse,
            ids,
            counts,
            starts,
            visible,
            full,
            teacher_q.shape[1],
            teacher_q.shape[2],
            width,
            ids.shape[-1],
            mode,
            block_size,
            scale,
            16,
            64,
            num_stages=1,
        )
        lse = full
    losses = torch.empty((rows,), device=q.device, dtype=torch.float32)
    dq, dw = torch.empty_like(q), torch.empty_like(weights)
    dk = torch.zeros_like(k, dtype=torch.float32)
    unit = q.new_ones((), dtype=torch.float32)
    for start in range(0, rows, _chunk_rows(stride)):
        end = min(start + _chunk_rows(stride), rows)
        # Mode 4 is indexed by global span id, not by the local query row.
        key_table = ids if mode == 4 else ids[start:end]
        bounds = (key_table, counts[start:end], starts[start:end], visible[start:end])
        readers = None if multiplicity is None else multiplicity[start:end]
        scores = score_chunk(
            q[start:end],
            k,
            weights[start:end],
            *bounds,
            width=width,
            stride=stride,
            mode=mode,
            block_size=block_size,
        )
        target = _target_chunk(
            teacher_q[start:end],
            teacher_k,
            lse[start:end],
            *bounds,
            width=width,
            stride=stride,
            mode=mode,
            block_size=block_size,
            scale=scale,
        )
        stats = torch.empty((end - start, 3), device=q.device, dtype=torch.float32)
        _loss_kernel[(end - start,)](
            scores, target, stats, losses[start:end], divisor, readers, stride, coefficient, 1024
        )
        # Turn the score tile into dScore while its target and row stats are live.
        _loss_grad_kernel[(end - start, triton.cdiv(stride, 1024))](
            scores, target, stats, divisor, unit, scores, readers, stride, coefficient, 1024
        )
        del target, stats
        dq_chunk = torch.zeros_like(q[start:end], dtype=torch.float32)
        dw_chunk = torch.zeros_like(weights[start:end], dtype=torch.float32)
        _score_backward_kernel[(end - start, triton.cdiv(width, 64))](
            q[start:end],
            k,
            weights[start:end],
            *bounds,
            scores,
            dq_chunk,
            dk,
            dw_chunk,
            q.shape[1],
            q.shape[2],
            stride,
            width,
            ids.shape[-1],
            mode,
            block_size,
            q.shape[-1] ** -0.5 * q.shape[-2] ** -0.5,
            64,
        )
        dq[start:end].copy_(dq_chunk)
        dw[start:end].copy_(dw_chunk)
        del scores, dq_chunk, dw_chunk
    return losses.sum(), (dq, dk.to(k.dtype), dw)


class _Dsv41IndexerSparseAttn(torch.autograd.Function):
    """Prefix variant of the stock joint attention/KL autograd function.

    Stock ``_CSA2IndexerSparseAttn`` copy (pinned at ``a944e4fc873c``) whose
    loss precompute scales each query row by its reader multiplicity.
    """

    @staticmethod
    def forward(
        ctx,
        q,
        local,
        global_kv,
        sink,
        iq,
        ik,
        weights,
        window,
        indices,
        topk_length,
        q_padding_mask,
        starts,
        visible,
        divisor,
        ids,
        counts,
        options,
        query_shape,
        multiplicity,
    ):
        stock = _stock()
        width, mode, block_size, scale, coefficient = options
        kv = torch.cat((local, global_kv))
        out, lse, _ = stock.fused_sparse_attention._csa_fwd_flash_mla(
            q, kv, indices, scale, attn_sink=sink, topk_length=topk_length
        )
        del kv
        # Sparse supervision has exactly the main attention's support. FlashMLA
        # returns natural-log LSE excluding sink, matching V4's Path B contract.
        sparse = mode == 2
        teacher_q, teacher_lse = q, lse
        if query_shape is not None:
            seq_len, batch = query_shape
            teacher_q = (
                q.reshape(seq_len, batch, q.shape[1], q.shape[2])
                .transpose(0, 1)
                .reshape(-1, q.shape[1], q.shape[2])
                .contiguous()
            )
            teacher_lse = (
                lse.reshape(seq_len, batch, -1)
                .transpose(0, 1)
                .reshape(-1, lse.shape[-1])
                .contiguous()
            )
        teacher_lse = (
            torch.logaddexp(teacher_lse, sink.unsqueeze(0))
            if sparse
            else stock.fused_csa_window_lse(teacher_q, local, sink, window, scale)
        )
        loss, gradients = _precompute_dsv41_indexer_loss(
            iq,
            ik,
            weights,
            teacher_q,
            global_kv,
            teacher_lse,
            ids,
            counts,
            starts,
            visible,
            divisor,
            options,
            full_lse=sparse,
            multiplicity=multiplicity,
        )
        ctx.save_for_backward(
            q, local, global_kv, sink, indices, topk_length, q_padding_mask, out, lse, *gradients
        )
        ctx.scale = scale
        ctx.set_materialize_grads(False)
        return out, loss

    @staticmethod
    def backward(ctx, grad_out, grad_loss):
        stock = _stock()
        q, local, global_kv, sink, indices, topk_length, q_padding_mask, out, lse, diq, dik, dw = (
            ctx.saved_tensors
        )
        dq = dlocal = dglobal = dsink = None
        if grad_out is not None:
            kv = torch.cat((local, global_kv))
            dq, dkv, dsink = stock.fused_sparse_attention._csa_bwd_cudnn(
                q,
                kv,
                out,
                grad_out,
                lse,
                sink,
                indices,
                ctx.scale,
                topk_length=topk_length,
                q_padding_mask=q_padding_mask,
            )
            dlocal, dglobal = dkv.split((local.shape[0], global_kv.shape[0]))
        gradients = (
            (None, None, None)
            if grad_loss is None
            else tuple(g * grad_loss for g in (diq, dik, dw))
        )
        return dq, dlocal, dglobal, dsink, *gradients, *([None] * 12)


def fused_dsv41_indexer_sparse_attn(
    inputs,
    query: Tensor,
    local_kv: Tensor,
    global_kv: Tensor,
    attn_sink: Tensor,
    window_indices: Tensor | None,
    global_indices: Tensor,
    softmax_scale: float,
    loss_coeff: float,
    sparse_loss: bool,
    calculate_per_token_loss: bool = False,
    *,
    global_kv_flat: Tensor | None = None,
    attention_indices: Tensor | None = None,
    attention_topk_length: Tensor | None = None,
    q_padding_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Prefix variant of stock ``fused_csa2_indexer_sparse_attn`` for THD batches.

    Requires prepared inputs carrying a prefix THD layout. Key addressing uses
    the per-span path table (mode 4), and the supervision weights each query
    row by its reader multiplicity.
    """
    stock = _stock()
    prefix = (
        inputs.thd_layout.prefix
        if inputs.thd_layout is not None and getattr(inputs.thd_layout, 'prefix', None) is not None
        else None
    )
    if prefix is None:
        raise ValueError("Prefix fused sparse attention requires marked prefix THD inputs")
    if window_indices is None and not (sparse_loss and attention_indices is not None):
        raise ValueError("Only THD sparse loss with final attention indices can omit the window.")
    iq, ik, w = inputs.q, inputs.k, inputs.weights
    starts, visible = inputs.starts, inputs.visible
    q, local = query.contiguous(), local_kv.contiguous()
    global_flat = global_kv.squeeze(1) if global_kv_flat is None else global_kv_flat
    window = None if window_indices is None else window_indices.contiguous()
    topk = global_indices.contiguous()
    counts = visible
    if sparse_loss:
        # Top-k already contains causal physical addresses selected from the path.
        ids, width, mode, block_size = topk, topk.shape[-1], 2, 1
        starts = torch.zeros_like(visible)
        visible = torch.full_like(visible, ik.size(0))
    else:
        if inputs.candidates is not None:
            raise ValueError('Prefix candidate loss requires the reference path')
        ids = prefix.path_groups
        starts, visible = prefix.span_ids, prefix.visible
        width, mode, block_size = ids.shape[1], 4, 1
    divisor = inputs.loss_divisor(calculate_per_token_loss)
    if attention_indices is None:
        attention_indices = torch.cat(
            (window, torch.where(topk >= 0, topk + local.shape[0], -1)), -1
        )
    if attention_topk_length is None:
        attention_indices, attention_topk_length = (
            stock.fused_sparse_attention._compact_flat_topk_idxs(attention_indices)
        )
    if q_padding_mask is None:
        q_padding_mask = attention_topk_length == 0
    output, loss = _Dsv41IndexerSparseAttn.apply(
        q,
        local,
        global_flat,
        attn_sink,
        iq,
        ik,
        w,
        window,
        attention_indices,
        attention_topk_length,
        q_padding_mask,
        starts,
        visible,
        divisor,
        ids,
        counts,
        (width, mode, block_size, softmax_scale, loss_coeff),
        None,
        prefix.multiplicity,
    )
    output = output.flatten(1)
    return output, loss
