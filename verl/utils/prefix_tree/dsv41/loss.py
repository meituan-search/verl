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
"""Reader-weighted native DSA indexer KL objective for prefix-tree batches.

``compute_dsv41_indexer_loss`` is a drop-in wrapper around stock Megatron's
``compute_dsa_indexer_loss``: without ``query_multiplicity`` it delegates to
the stock function untouched. With per-query reader weights it repeats the
stock preprocessing verbatim (pinned at Megatron ``a944e4fc873c``) and hands
the stock ``indexer_loss_from_target`` float row weights, which multiply each
row's KL by its weight and divide the mean reduction by the total weight —
exactly the prototype's ``query_multiplicity`` semantics without editing the
stock installation.
"""

from __future__ import annotations

from typing import Optional

import torch


def compute_dsv41_indexer_loss(
    index_scores: torch.Tensor,
    topk_indices: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    softmax_scale: float,
    loss_coeff: float,
    sparse_loss: bool,
    pg_collection,
    mask: Optional[torch.Tensor] = None,
    varlen_starts: Optional[torch.Tensor] = None,
    varlen_ends: Optional[torch.Tensor] = None,
    key_positions: Optional[torch.Tensor] = None,
    query_valid_rows: Optional[torch.Tensor] = None,
    calculate_per_token_loss: bool = False,
    non_compressed_lse: torch.Tensor | None = None,
    *,
    query_multiplicity: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute the reader-weighted DSA indexer KL loss for prefix-tree batches.

    Args:
        query_multiplicity: Optional nonnegative per-query-row weights [sq].
            Each query row's KL contribution is multiplied by its weight just
            before summing, and the mean reduction divides by the total weight
            (sum-of-weights) instead of the plain valid row count. Sum mode
            (``calculate_per_token_loss``) returns the weighted sum unchanged.
            ``None`` delegates to the stock ``compute_dsa_indexer_loss``.

    Returns:
        index_loss: KL divergence loss (scalar).
    """
    from megatron.core.transformer.experimental_attention_variant import dsa_layout, dsa_masking
    from megatron.core.transformer.experimental_attention_variant import dsa as _dsa
    from megatron.core.transformer.experimental_attention_variant import dsa_indexer_loss

    if query_multiplicity is None:
        return _dsa.compute_dsa_indexer_loss(
            index_scores,
            topk_indices,
            query,
            key,
            softmax_scale,
            loss_coeff,
            sparse_loss,
            pg_collection,
            mask=mask,
            varlen_starts=varlen_starts,
            varlen_ends=varlen_ends,
            key_positions=key_positions,
            query_valid_rows=query_valid_rows,
            calculate_per_token_loss=calculate_per_token_loss,
            non_compressed_lse=non_compressed_lse,
        )

    query, _ = dsa_layout.ensure_sbhd(query, "query")
    key, _ = dsa_layout.ensure_sbhd(key, "key")

    sq, b, np, hn = query.size()
    sk = key.size(0)
    if query_multiplicity.ndim != 1 or query_multiplicity.numel() != sq:
        raise ValueError(
            f"query_multiplicity must be a 1D tensor of length sq={sq}, "
            f"got shape {tuple(query_multiplicity.shape)}"
        )
    query_valid_rows = dsa_masking.normalize_query_valid_rows(
        query_valid_rows, b=b, sq=sq, device=index_scores.device
    )

    varlen_starts, varlen_ends, key_positions = dsa_masking.normalize_varlen_bounds(
        mask=mask,
        varlen_starts=varlen_starts,
        varlen_ends=varlen_ends,
        key_positions=key_positions,
        sk=sk,
        device=index_scores.device,
    )

    # [sq, b, np, hn] -> [b, np, sq, hn] -> [b * np, sq, hn]
    query = query.permute(1, 2, 0, 3).reshape(b * np, sq, hn)
    # [sk, b, np, hn] -> [b, np, hn, sk] -> [b * np, hn, sk]
    key = key.permute(1, 2, 3, 0).reshape(b * np, hn, sk)
    # Compute attention scores [b * np, sq, sk]
    attention_scores = torch.bmm(query.float(), key.float()) * softmax_scale
    # Reshape to [b, np, sq, sk]
    attention_scores = attention_scores.reshape(b, np, sq, sk)
    if varlen_starts is not None:
        attention_scores = dsa_masking.apply_starts_ends_mask_to_scores(
            attention_scores, varlen_starts, varlen_ends, key_positions
        )
        index_scores = dsa_masking.apply_starts_ends_mask_to_scores(
            index_scores, varlen_starts, varlen_ends, key_positions
        )
        base_valid_mask = (
            dsa_masking.build_valid_mask_from_starts_ends(varlen_starts, varlen_ends, key_positions)
            .unsqueeze(0)
            .expand(b, sq, sk)
        )
    else:
        _, attn_score_mask, index_score_mask, base_valid_mask = dsa_masking.prepare_additive_mask(
            mask, sq=sq, sk=sk, b=b, device=attention_scores.device
        )
        # [b, np, sq, sk] + [1/b, 1, sq, sk] -> [b, np, sq, sk]
        attention_scores += attn_score_mask
        # [b, sq, sk] + [1/b, sq, sk] -> [b, sq, sk]
        index_scores += index_score_mask

    # index_mask [b, sq, sk]
    index_mask = torch.full(
        (b, sq, sk), float("-inf"), dtype=torch.float32, device=attention_scores.device
    )
    dsa_masking.scatter_topk_into_index_mask(index_mask, topk_indices, seq_chunk_size=256)

    if sparse_loss:
        # [b, np, sq, sk] + [b, 1, sq, sk] -> [b, np, sq, sk]
        attention_scores += index_mask.view(b, 1, sq, sk)
        # [b, sq, sk] + [b, sq, sk] -> [b, sq, sk]
        index_scores += index_mask
        index_valid_mask = base_valid_mask & (index_mask == 0)
    else:
        index_valid_mask = base_valid_mask
    attention_valid_mask = index_valid_mask if sparse_loss else base_valid_mask

    # [b, np, sq, sk] -> [b, np, sq, sk]
    attention_scores = _dsa._compute_indexer_teacher_probabilities(
        attention_scores, attention_valid_mask, non_compressed_lse=non_compressed_lse
    )
    # [b, sq, sk] -> [b, sq, sk]
    index_log_scores = dsa_masking.masked_log_softmax(
        index_scores.float(), index_valid_mask, dim=-1
    )

    # Sum attention scores across heads.
    # [batch, heads, seqlen_q, seqlen_k] -> [batch, seqlen_q, seqlen_k]
    attention_scores = attention_scores.sum(dim=1)
    if pg_collection.tp.size() > 1:
        # attention scores are scattered to TP ranks in head dimension.
        torch.distributed.all_reduce(attention_scores.contiguous(), group=pg_collection.tp)
    # The target is already non-negative because it is a sum of softmax probabilities.
    attention_scores = _dsa._normalize_indexer_teacher_target(attention_scores, non_compressed_lse)
    # Stock indexer_loss_from_target already treats query_valid_rows as float row
    # weights: kl_per_row * weights, mean divided by weights.sum(). Combining the
    # valid mask with the reader multiplicity reproduces the prototype's
    # query_multiplicity reduction without modifying the stock helper.
    row_weights = None
    if query_valid_rows is not None:
        row_weights = query_valid_rows.to(dtype=torch.float32, device=attention_scores.device)
    multiplicity = query_multiplicity.to(dtype=torch.float32, device=attention_scores.device)
    row_weights = (
        multiplicity.expand(b, sq)
        if row_weights is None
        else row_weights * multiplicity.unsqueeze(0)
    )
    return dsa_indexer_loss.indexer_loss_from_target(
        attention_scores,
        index_log_scores,
        loss_coeff,
        query_valid_rows=row_weights,
        calculate_per_token_loss=calculate_per_token_loss,
    )
