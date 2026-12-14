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
"""Supply tree row positions to DSv4.1's existing MLA rotary operators.

Stock Megatron is imported unmodified; the fused Triton entry point is wrapped
with verl-side row chunking because the stock kernels keep their row program
ids in int32, whose flattened row offsets overflow above 65535 rows. Each
chunk call reuses the stock kernel, so forward and backward numerics match the
prototype's int64-promoted kernels while the stock installation stays clean.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import MLATransformerConfig

# One stock fused-MLA-RoPE program row can address up to
# heads * (nope_dim + emb_dim) elements; 65535 rows keeps every pid_m-derived
# offset inside int32 (65535 * 32768 < 2**31), matching the prototype's
# "promote row program ids to int64 above 65535 rows" fix.
_SAFE_FUSED_ROPE_ROWS = 65535


def _fused_mla_rope_out_of_place_long_rows(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    nope_dim: int,
    pos_dim: int,
    cu_seqlens_q: Tensor,
    position_ids: Tensor,
    *,
    inverse: bool,
) -> Tensor:
    """Apply the stock fused MLA RoPE in int32-safe row chunks.

    The stock kernel is row-local, so chunked calls with sliced
    ``position_ids`` and per-chunk ``[0, rows]`` prefixes produce the same
    values and gradients as one unchunked call, while keeping each kernel
    launch's row program ids inside int32.
    """
    from megatron.core.fusions.fused_mla_yarn_rope_apply import fused_mla_rope_out_of_place

    rows = x.shape[0]
    if rows <= _SAFE_FUSED_ROPE_ROWS:
        return fused_mla_rope_out_of_place(
            x,
            cos,
            sin,
            nope_dim,
            pos_dim,
            cu_seqlens_q=cu_seqlens_q,
            inverse=inverse,
            remove_interleaving=True,
            position_ids=position_ids,
        )
    outputs = []
    for begin in range(0, rows, _SAFE_FUSED_ROPE_ROWS):
        end = min(begin + _SAFE_FUSED_ROPE_ROWS, rows)
        chunk = end - begin
        outputs.append(
            fused_mla_rope_out_of_place(
                x[begin:end],
                cos,
                sin,
                nope_dim,
                pos_dim,
                cu_seqlens_q=position_ids.new_tensor([0, chunk], dtype=cu_seqlens_q.dtype),
                inverse=inverse,
                remove_interleaving=True,
                position_ids=position_ids[begin:end],
            )
        )
    return torch.cat(outputs, dim=0)


def apply_prefix_rope(
    x: Tensor,
    rotary_pos_emb: nn.Module,
    config: MLATransformerConfig,
    position_ids: Tensor,
    *,
    max_seqlen: int,
    cp_group: torch.distributed.ProcessGroup,
    inverse: bool = False,
) -> Tensor:
    """Rotate packed token or compressed rows without changing shared input storage.

    ``position_ids`` are absolute *within the original path*, not BFS offsets or
    group ordinals. The caller supplies pair-start IDs for both compressed streams
    and a host-known table bound. The same unstrided frequencies serve all streams.
    """
    if config.dsv4_version != 'v4.1':
        raise ValueError('Prefix rotary requires DSv4.1 CSA2')
    if x.ndim not in (3, 4) or (x.ndim == 4 and x.size(1) != 1):
        raise ValueError('Expected [T,H,D] or [T,1,H,D]')
    if position_ids.shape != (x.size(0),) or position_ids.device != x.device:
        raise ValueError('Expected one position ID per local row on the input device')
    if position_ids.dtype not in (torch.long, torch.int32):
        raise TypeError('Position IDs must be int32 or int64')
    if not x.size(0):
        return x
    if max_seqlen < 1:
        raise ValueError('Nonempty rotary input requires a positive table bound')
    ids = position_ids.contiguous()
    # Triton uses IDs as unchecked table offsets. Do not synchronize CUDA to get a max.
    torch._assert_async(((ids >= 0) & (ids < max_seqlen)).all(), 'Position ID outside YaRN table')
    dim = config.qk_pos_emb_head_dim
    if config.apply_rope_fusion:
        from megatron.core.fusions.fused_mla_yarn_rope_apply import fused_mla_rope_out_of_place

        cos, sin = rotary_pos_emb.get_cached_cos_sin(
            max_seqlen, dtype=x.dtype, packed_seq=True, mscale=1.0
        )
        # In explicit-ID mode the packed prefix selects the THD input format only;
        # the kernel does not use it to derive positions or apply another CP offset.
        cu = torch.arange(0, x.size(0) + 1, x.size(0), device=x.device, dtype=torch.int32)
        squeeze = x.ndim == 4
        out = _fused_mla_rope_out_of_place_long_rows(
            x.squeeze(1) if squeeze else x,
            cos,
            sin,
            x.size(-1) - dim,
            dim,
            cu,
            ids,
            inverse=inverse,
        )
        return out.unsqueeze(1) if squeeze else out

    from megatron.core.models.common.embeddings import apply_rotary_pos_emb

    freqs = rotary_pos_emb(max_seqlen, packed_seq=True)
    if isinstance(freqs, tuple):
        freqs = freqs[0]
    content, rotary = x.split((x.size(-1) - dim, dim), dim=-1)
    rotated = apply_rotary_pos_emb(
        rotary,
        freqs.index_select(0, ids),
        config=config,
        cu_seqlens=None,
        cp_group=cp_group,
        mscale=1.0,
        mla_rotary_interleaved=True,
        inverse=inverse,
        mla_output_remove_interleaving=True,
    )
    return torch.cat((content, rotated), dim=-1)
