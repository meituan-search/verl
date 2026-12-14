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
"""Adapt a verl microbatch view for non-overlapping CSA2 ratio-two compression.

The global trie, sample order, BFS packing, boundary labels and restore map belong to
verl. Only the sharing boundary changes: incomplete pairs cannot be shared with a
continuation. This module is optional and does not import Megatron on the packed path.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

if TYPE_CHECKING:
    from verl.utils.prefix_tree.magi import PrefixTreeMagiBatch
    from verl.utils.prefix_tree.tree import PrefixSubTrie


def _align_pairs(subtrie: PrefixSubTrie) -> PrefixSubTrie:
    """Move each incomplete shared pair into the outgoing spans of a detached view."""
    from verl.utils.prefix_tree.tree import TrieNode

    if not any(n.children and (n.sample_start + len(n.input_ids)) % 2 for n in subtrie.nodes):
        return subtrie

    # PrefixSubTrie serializes just the view, not its global source or MAGI cache.
    # Visit parents before children: an incoming tail also changes the child's start.
    view = copy.deepcopy(subtrie)
    endpoints = set(view.leaf_node_ids)
    next_id = max(n.node_idx for n in view.nodes) + 1
    moved = {}
    kept = []
    for node in view.nodes:
        if not node.children or len(node.input_ids) % 2 == 0:
            kept.append(node)
            continue
        tail = node.input_ids[-1:]
        node.input_ids = node.input_ids[:-1]
        parent = node if len(node.input_ids) else node.ancestor
        if parent is node:
            kept.append(node)
        elif parent is not None:
            del parent.children[node.node_idx]

        children = list(node.children.values())
        node.children.clear()
        for child in children:
            # Siblings can now start with the same token. PrefixSubTrie keys its
            # children by node ID, unlike the global trie's first-token dictionary.
            child.input_ids = np.concatenate((tail, child.input_ids))
            child.sample_start -= 1
            child.ancestor = parent
            if parent is not None:
                parent.children[child.node_idx] = child

        if node.node_idx in endpoints:
            # A strict prefix needs its own unpaired terminal, never a padded pair.
            terminal = TrieNode(
                input_ids=tail,
                ancestor=parent,
                sample_start=node.sample_start + len(node.input_ids),
            )
            terminal.node_idx = next_id
            moved[node.node_idx] = next_id
            if parent is not None:
                parent.children[next_id] = terminal
            kept.append(terminal)
            next_id += 1

    view.nodes = kept
    view.leaf_node_ids = [moved.get(i, i) for i in view.leaf_node_ids]
    view.leaf_ids = np.array([moved.get(i, i) for i in view.leaf_ids], dtype=np.int64)
    return view


def _check_paths(samples, positions, params):
    """Reject inconsistent readers instead of silently taking the verl owner's data."""
    checks = []
    for sample_id, chain, last in zip(
        params.leaf_to_sample, params._leaf_ancestor_ranges, params.leaf_ranges, strict=True
    ):
        offset = 0
        for start, end in (*chain, last):
            if start == end:
                continue
            stop = offset + end - start
            if stop > len(samples[sample_id]):
                raise ValueError('Subtrie path exceeds sample length')
            checks.append(
                (samples[sample_id][offset:stop] == params.tree_packed_tokens[start:end]).all()
            )
            if positions is not None:
                checks.append(
                    (
                        positions[sample_id][offset:stop]
                        == params.tree_packed_position_ids[start:end]
                    ).all()
                )
            offset = stop
        if offset != len(samples[sample_id]):
            raise ValueError('Subtrie path length does not match sample')
    valid = torch.stack(checks).all()
    message = 'Samples sharing a prefix must agree on tokens and position IDs'
    if valid.is_cuda:
        torch._assert_async(valid, message)
    elif not valid:
        raise ValueError(message)


def build_prefix_batch(
    samples: Sequence[Tensor],
    subtrie: PrefixSubTrie,
    position_ids_by_sample: Sequence[Tensor] | None = None,
    cp_size: int = 1,
    *,
    max_position_embeddings: int | None = None,
    local_alignment: int = 1,
) -> PrefixTreeMagiBatch:
    """Pack an existing verl subtrie without constructing a dense MAGI/flex attention key."""
    from verl.utils.prefix_tree.magi import PackRestorationParam, PrefixTreeMagiBatch
    from verl.utils.prefix_tree.utils import build_layout_from_tree_node

    if not samples or subtrie is None or cp_size < 1:
        raise ValueError('Expected a nonempty verl microbatch, its subtrie and positive CP size')
    if sorted(subtrie.leaf_to_sample) != list(range(len(samples))):
        raise ValueError(
            'Subtrie must cover the microbatch exactly once in local sample coordinates'
        )
    if any(s.ndim != 1 or s.numel() == 0 for s in samples):
        raise ValueError('Expected nonempty 1D token sequences')
    if position_ids_by_sample is not None and (
        len(position_ids_by_sample) != len(samples)
        or any(p.shape != s.shape for p, s in zip(position_ids_by_sample, samples))
    ):
        raise ValueError('Expected one position ID per token')
    view = _align_pairs(subtrie)
    params = build_layout_from_tree_node(samples, view, position_ids_by_sample)
    _check_paths(samples, position_ids_by_sample, params)
    real = params.total_seqlen_q
    # Storage-only padding keeps BF16 GEMMs on the same tile geometry as aligned
    # packed inputs. It never enters the span prefixes, label registry or loss.
    if type(local_alignment) is not int or local_alignment < 1:
        raise ValueError('local_alignment must be a positive integer')
    alignment = math.lcm(local_alignment, 2 if cp_size > 1 else 1)
    pad = (-real) % (alignment * cp_size)
    ids, pids = params.tree_packed_tokens, params.tree_packed_position_ids
    batch = PrefixTreeMagiBatch(
        tree_packed_input_ids=F.pad(ids, (0, pad)) if pad else ids,
        tree_packed_position_ids=F.pad(pids, (0, pad)) if pad else pids,
        tree_packed_labels=params.tree_packed_labels,
        magi_key=None,
        flex_key=None,
        subtrie=view,
        real_tokens=real,
        restoration=PackRestorationParam(
            segment_ranges=params.leaf_ranges,
            prefix_range=params.prefix_range,
            ancestor_segment_ranges=params._leaf_ancestor_ranges,
            boundary_registry=params.boundary_registry,
        ),
    )
    # Avoid a per-layer device-to-host maximum. For offset CUDA IDs the caller
    # can provide the known table bound; standard paths use their original lengths.
    bound = max(map(len, samples))
    if max_position_embeddings is not None:
        bound = max_position_embeddings
    elif position_ids_by_sample is not None and not pids.is_cuda:
        bound = max(bound, int(pids.max()) + 1)
    if pids.dtype not in (torch.int32, torch.int64) or bound <= 0:
        raise ValueError('Position IDs must be integer indices into a nonempty rotary table')
    if position_ids_by_sample is not None:
        in_range = ((pids >= 0) & (pids < bound)).all()
        if pids.is_cuda:
            torch._assert_async(in_range, 'Position outside table; supply max_position_embeddings')
        elif not in_range:
            raise ValueError('Position outside the supplied rotary table bound')
    batch._rope_bound = bound
    return batch


def restore_prefix_output(flat: Tensor, batch: PrefixTreeMagiBatch) -> Tensor:
    """Restore layer outputs with verl, preserving the dtype seen by the next layer."""
    from verl.utils.prefix_tree.magi import restore_flat_to_nested

    # verl concatenates slices for each reader. Accumulate the backward sum over
    # those slices in FP32, then round once at the boundary of the shared layer.
    if flat.requires_grad and flat.dtype in (torch.float16, torch.bfloat16):
        return restore_flat_to_nested(flat.float(), batch).to(flat.dtype)
    return restore_flat_to_nested(flat, batch)


def prefix_logprobs(
    hidden: Tensor,
    weight: Tensor,
    batch: PrefixTreeMagiBatch,
    config,
    *,
    cp_group: torch.distributed.ProcessGroup,
    temperature: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Run verl's LCE, per-reader boundary patch and restoration on contiguous CP ranks.

    The returned per-sample vectors are replicated. Apply the same loss on each
    rank; only the rank owning the underlying row receives its gradient.
    """
    from verl.utils.prefix_tree.forward import _run_lce, post_processing_packed_lce
    from verl.utils.prefix_tree.magi import restore_flat_to_nested

    from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

    size, rank = (cp_group.size(), cp_group.rank()) if cp_group is not None else (1, 0)
    if config.sequence_parallel or config.context_parallel_size != size:
        raise ValueError('Prefix LCE requires TP1 and the configured static CP partition')
    rows = hidden.size(0)
    if rows * size != batch.tree_packed_input_ids.numel():
        raise ValueError('Expected a contiguous local slice of the padded batch')
    begin, end = rank * rows, (rank + 1) * rows
    registry = batch.restoration.boundary_registry or []
    local_registry = [(pos - begin, leaves) for pos, leaves in registry if begin <= pos < end]
    # Keep transient loss graphs off the cached batch; never rewrite its labels.
    local = replace(batch, restoration=replace(batch.restoration, boundary_registry=local_registry))
    lp, entropy = _run_lce(
        hidden,
        weight,
        batch.tree_packed_labels[begin:end],
        float(temperature),
        config,
        magi_key=None,
        pt_batch=local,
    )
    # _run_lce treats its local addresses as flat. Only the boundary exchange
    # and final restore consume global positions.
    local.restoration = batch.restoration
    local._boundary_local_vals = [
        (pos + begin, sid, value) for pos, sid, value in getattr(local, '_boundary_local_vals', ())
    ]
    # At verl b72056ecc8fe this postprocessor's magi_key is solely the non-None
    # switch for its owner-only CP exchange. Never pass it to MAGI dispatch or LCE.
    post_processing_packed_lce(local, magi_key=cp_group if size > 1 else None)
    if size > 1:
        main = gather_from_sequence_parallel_region(
            torch.stack((lp, entropy), dim=-1), tensor_parallel_output_grad=False, group=cp_group
        )
        lp, entropy = main.unbind(-1)
    return (
        restore_flat_to_nested(lp[: batch.real_tokens], local, apply_boundary_patch=True),
        restore_flat_to_nested(entropy[: batch.real_tokens], local),
    )
