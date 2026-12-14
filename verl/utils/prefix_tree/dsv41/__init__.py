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
"""DSv4.1 ratio-2 prefix-tree support for stock Megatron CSA2, owned by verl.

Importing this package requires only torch and numpy; Megatron and Triton are
imported lazily inside the functions that need them, mirroring the pinned
prototype bridge. Install the runtime patch explicitly (and idempotently)
before constructing layers or models::

    from verl.utils.prefix_tree.dsv41 import (
        apply_dsv41_prefix_tree_patch,
        build_prefix_batch,
        prepare_prefix_attention,
        restore_prefix_output,
        prefix_logprobs,
    )
    apply_dsv41_prefix_tree_patch()

Model boundary (marked ordinary ``PackedSeqParams``; see ``prepare_prefix_attention``)::

    pb = build_prefix_batch(samples, subtrie, position_ids_by_sample=positions,
                            cp_size=cp.size(), max_position_embeddings=...,
                            local_alignment=256)
    local_ids = pb.tree_packed_input_ids.chunk(cp.size())[cp.rank()]
    marked = prepare_prefix_attention(pb, local_ids.device,
                                      model_config.csa_window_size, cp)
    out = model(input_ids=local_ids.unsqueeze(0), attention_mask=None,
                position_ids=local_pos.unsqueeze(0), packed_seq_params=marked)

Layer boundary (direct, prototype-exact)::

    layer(hidden, None, csa2_state=CSA2State(), prefix_batch=pb)

The patched DSv4.1 hybrid attention accepts ``prefix_batch`` and a *marked*
``packed_seq_params`` independently; unmarked packed runs and standard runs
delegate to the untouched stock Megatron implementations.

Benchmark-facing symbols (``fused_prefix_topk``, ``score_chunk``,
``SCORE_CHUNK_MAX_BYTES``, ``select_compact_positions``) are lazy attributes of
this package so interception and matched-tile reuse bind the live module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from verl.utils.prefix_tree.dsv41.batch import (
    build_prefix_batch,
    prefix_logprobs,
    restore_prefix_output,
)
from verl.utils.prefix_tree.dsv41.prefix_attention import (
    PrefixIndices,
    prefix_indices,
    prepare_prefix_attention,
)

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "apply_dsv41_prefix_tree_patch",
    "build_prefix_batch",
    "restore_prefix_output",
    "prefix_logprobs",
    "prepare_prefix_attention",
    "PrefixIndices",
    "prefix_indices",
    "fused_prefix_topk",
    "score_chunk",
    "SCORE_CHUNK_MAX_BYTES",
    "select_compact_positions",
]

_LAZY_ATTRS = {
    "apply_dsv41_prefix_tree_patch": "verl.utils.prefix_tree.dsv41.patch",
    "fused_prefix_topk": "verl.utils.prefix_tree.dsv41.fused_indexer",
    "score_chunk": "verl.utils.prefix_tree.dsv41.fused_indexer",
}


def __getattr__(name: str):
    """Lazily import patch/fused symbols that pull in Megatron or Triton."""
    if name == "SCORE_CHUNK_MAX_BYTES":
        from verl.utils.prefix_tree.dsv41 import fused_indexer

        return fused_indexer.SCORE_CHUNK_MAX_BYTES
    module_name = _LAZY_ATTRS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


def select_compact_positions(scores: "Tensor", valid_lengths: "Tensor", topk: int):
    """Re-export of the stock stable-radix selector (lazy Megatron import)."""
    from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_candidates import (
        select_compact_positions as _stock,
    )

    return _stock(scores, valid_lengths, topk)
