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
"""Lower verl's existing BFS spans to CSA2 window and compressed-key addresses.

This module owns the verl-side half of the DSv4.1 ratio-2 prefix-tree support:
``PrefixIndices`` (tree row map per verl span), the ``prefix_indices`` compiler,
``prepare_prefix_attention`` (prefix batch -> marked stock ``PackedSeqParams``)
and the prefix-carrying THD layout subclasses the runtime patch attaches to
stock Megatron layouts. Only sparse-attention metadata lives here; all token
storage and restoration stay in verl.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

if TYPE_CHECKING:
    from megatron.core.packed_seq_params import PackedSeqParams

    from verl.utils.prefix_tree.magi import PrefixTreeMagiBatch


@dataclass(frozen=True, eq=False)
class PrefixIndices:
    """Only sparse-attention metadata. All token storage and restoration stay in verl."""

    cu: Tensor
    max_span: int
    max_seqlen: int
    position_ids: Tensor
    global_positions: Tensor
    window: Tensor
    span_ids: Tensor
    path_groups: Tensor
    visible: Tensor
    pair_starts: Tensor
    multiplicity: Tensor
    expanded_count: int

    def physical_groups(self) -> Tensor:
        """Physical group addresses in path order, -1 for future or missing groups."""
        ids = self.path_groups.index_select(0, self.span_ids)
        columns = torch.arange(ids.size(1), device=ids.device)
        return ids.masked_fill(columns >= self.visible[:, None], -1)

    def mask(self, capacity: int, candidates=None) -> Tensor:
        """Native selector mask; the extra column absorbs all invalid addresses."""
        ids = self.physical_groups()
        if candidates is not None and not isinstance(candidates, Tensor):
            ids = ids.masked_fill(~candidates.to_mask(ids.size(1)), -1)
        keep = ids.new_zeros((ids.size(0), capacity + 1), dtype=torch.bool)
        keep.scatter_(1, ids.masked_fill(ids < 0, capacity), True)
        mask = keep[:, :capacity]
        return mask & candidates if isinstance(candidates, Tensor) else mask


def prefix_indices(
    batch: PrefixTreeMagiBatch, window: int, cp_size: int, rank: int, device: torch.device
) -> PrefixIndices:
    """Compile one row map per verl span; never use adjacent BFS spans as history."""
    nodes = list(batch.subtrie.bfs())
    lengths = [len(node.input_ids) for node in nodes]
    total = batch.tree_packed_input_ids.numel()
    if not lengths or sum(lengths) != batch.real_tokens or total < batch.real_tokens:
        raise ValueError('Inconsistent verl prefix batch')
    if window < 1 or not 0 <= rank < cp_size or total % cp_size:
        raise ValueError('Invalid prefix window or CP partition')
    local = total // cp_size
    begin, stop = rank * local, (rank + 1) * local
    max_path = max(n.sample_start + length for n, length in zip(nodes, lengths))
    cu = np.cumsum([0, *lengths], dtype=np.int32)
    ends = Counter(batch.subtrie.leaf_node_ids)
    for node in reversed(nodes):
        if node.ancestor is not None:
            ends[node.ancestor.node_idx] += ends[node.node_idx]
    # Store ancestor group addresses once per span, rather than per query.
    paths = np.zeros((len(nodes), max_path // 2), dtype=np.int64)
    starts = []
    history = {}
    owners = np.zeros(local, dtype=np.int64)
    visible = np.zeros(local, dtype=np.int64)
    weights = np.zeros(local, dtype=np.int64)
    windows = np.full((local, window), -1, dtype=np.int32)
    for i, node in enumerate(nodes):
        first, last = int(cu[i]), int(cu[i + 1])
        depth = node.sample_start
        if depth % 2 or (node.children and lengths[i] % 2):
            raise ValueError('Use a pair-aligned verl subtrie for CSA2')
        if node.ancestor is not None:
            parent, previous = history[node.ancestor]
            paths[i, : depth // 2] = paths[parent, : depth // 2]
        else:
            previous = np.full(window - 1, -1, dtype=np.int32)
        count = lengths[i] // 2
        paths[i, depth // 2 : depth // 2 + count] = np.arange(len(starts), len(starts) + count)
        starts.extend(range(first, last - 1, 2))
        history_rows = np.concatenate((previous, np.arange(first, last, dtype=np.int32)))
        history[node] = (i, history_rows[lengths[i] :])
        left, right = max(begin, first), min(stop, last)
        if left >= right:
            continue
        sl = slice(left - begin, right - begin)
        owners[sl] = i
        weights[sl] = ends[node.node_idx]
        visible[sl] = (depth + np.arange(left - first, right - first) + 1) // 2
        windows[sl] = np.lib.stride_tricks.sliding_window_view(history_rows, window)[
            left - first : right - first
        ]

    def tensor(values):
        return torch.as_tensor(values, device=device)

    positions = batch.tree_packed_position_ids.to(device=device, dtype=torch.long).reshape(-1)
    return PrefixIndices(
        cu=tensor(cu),
        max_span=max(lengths),
        max_seqlen=getattr(batch, '_rope_bound', max_path),
        position_ids=positions[begin:stop],
        global_positions=positions,
        window=tensor(windows),
        span_ids=tensor(owners),
        path_groups=tensor(paths),
        visible=tensor(visible),
        pair_starts=tensor(np.asarray(starts, dtype=np.int64)),
        multiplicity=tensor(weights),
        expanded_count=sum(length * ends[n.node_idx] for n, length in zip(nodes, lengths)),
    )


def prepare_prefix_attention(
    batch: PrefixTreeMagiBatch,
    hidden_states: Tensor | torch.device,
    window: int,
    cp_group: torch.distributed.ProcessGroup,
) -> PackedSeqParams:
    """Use ordinary contiguous THD compression, treating each aligned span as a segment.

    ``hidden_states`` is normally the local hidden tensor; a bare ``torch.device``
    is accepted at the model boundary where the hidden rows are not materialized
    yet. The row-shape check is then deferred to the patched DSv4.1 attention
    forward. The marked ``PackedSeqParams`` is cached on the batch, so the model
    boundary and every layer share one ``PrefixIndices`` object.
    """
    from megatron.core.packed_seq_params import PackedSeqParams

    cp_size, rank = (cp_group.size(), cp_group.rank()) if cp_group is not None else (1, 0)
    if isinstance(hidden_states, torch.device):
        device = hidden_states
    else:
        device = hidden_states.device
        if hidden_states.shape[:2] != (batch.tree_packed_input_ids.numel() // cp_size, 1):
            raise ValueError('Expected one local hidden row per assigned prefix token')
    key = (cp_group, rank, cp_size, device, window)
    params = getattr(batch, '_csa2_params', None)
    if params is not None and params[0] == key:
        return params[1]
    prefix = prefix_indices(batch, window, cp_size, rank, device)
    packed = PackedSeqParams(
        qkv_format='thd',
        cu_seqlens_q=prefix.cu,
        cu_seqlens_kv=prefix.cu,
        max_seqlen_q=prefix.max_span,
        max_seqlen_kv=prefix.max_span,
        cp_group=cp_group,
        cp_partition_mode='contiguous',
    )
    packed._csa2_prefix = prefix
    batch._csa2_params = (key, packed)
    return packed


def prefix_of_packed_seq_params(packed_seq_params) -> PrefixIndices | None:
    """Return the marked prefix metadata of a stock ``PackedSeqParams``, if any."""
    return getattr(packed_seq_params, '_csa2_prefix', None)


# ---------------------------------------------------------------------------
# Prefix-carrying THD layout wrappers around the stock Megatron layouts.
#
# The runtime patch routes stock layout construction through
# ``with_prefix_layout`` below. Stock instances are left untouched; marked
# batches receive a subclass instance that only adds the ``prefix`` field and
# the position override, so unmarked packed runs delegate to stock behavior.
# ---------------------------------------------------------------------------


def _prefix_layout_class(base):
    """Build (once per stock layout class) a frozen subclass with a ``prefix`` field."""

    cached = getattr(base, '_dsv41_prefix_layout', None)
    if cached is not None:
        return cached

    @dataclass(frozen=True, eq=False)
    class _PrefixLayout(base):
        """Stock layout plus the verl prefix metadata it was compiled from."""

        prefix: object = None

    _PrefixLayout.__name__ = f'Dsv41{base.__name__}'
    _PrefixLayout.__qualname__ = _PrefixLayout.__name__
    _PrefixLayout.__doc__ = base.__doc__
    base._dsv41_prefix_layout = _PrefixLayout
    return _PrefixLayout


def with_prefix_layout(layout, prefix: PrefixIndices, **overrides):
    """Rebuild a stock THD layout instance as the prefix-carrying subclass.

    ``overrides`` replaces stock fields (e.g. tree-row ``position_ids``); every
    other field is copied unchanged from the stock instance.
    """
    cls = _prefix_layout_class(type(layout))
    values = {field.name: getattr(layout, field.name) for field in fields(type(layout))}
    values.update(overrides)
    values['prefix'] = prefix
    return cls(**values)


def thd_layout_prefix(layout) -> PrefixIndices | None:
    """Return the attached prefix metadata of any THD layout instance."""
    return getattr(layout, 'prefix', None)
