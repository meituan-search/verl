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
"""Opt-in runtime patch: DSv4.1 ratio-2 prefix-tree support on stock Megatron.

Follows the ``verl.utils.prefix_tree.prefix_tree_patch_impl`` convention: import
stock Megatron classes unmodified and rebind only narrowly targeted module
functions and methods. Every wrapper delegates to the captured original stock
callable whenever no prefix metadata is present, so unmarked packed runs and
standard (unpacked) runs behave exactly like clean stock Megatron. Prefix runs
are reached only through a ``prefix_batch`` kwarg on the DSv4.1 hybrid
attention forward or a *marked* ``PackedSeqParams`` (carrying
``_csa2_prefix``, produced by ``prepare_prefix_attention``) threaded through
the ordinary stock model boundary.

Install explicitly and idempotently *before* constructing layers or models::

    from verl.utils.prefix_tree.dsv41 import apply_dsv41_prefix_tree_patch
    apply_dsv41_prefix_tree_patch()

Pinned against stock Megatron ``a944e4fc873c`` (branch ``dsv41``).
"""

from __future__ import annotations

import torch


def apply_dsv41_prefix_tree_patch() -> None:
    """Monkey-patch stock Megatron for DSv4.1 prefix-tree attention. Safe to call repeatedly."""

    from megatron.core.transformer.experimental_attention_variant import csa2 as _csa2
    from megatron.core.transformer.experimental_attention_variant.csa_utils import (
        csa2_indexer as _csa2_indexer,
    )
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as _dsv4,
    )
    from megatron.core.transformer.experimental_attention_variant.csa2 import (
        CompressedSparseAttention2,
        CSA2Indexer,
        CSA2State,
    )
    from megatron.core.transformer.experimental_attention_variant.csa_utils import (
        csa2_context_parallel as _cp,
    )
    from megatron.core.transformer.experimental_attention_variant.csa_utils import thd_utils as _thd
    from megatron.core.transformer.experimental_attention_variant.csa_utils.thd_utils import (
        CSA2THDCompressionLayout,
        CSA2THDLayout,
    )
    from megatron.core.transformer.experimental_attention_variant.csa_utils import (
        csa2_hybrid_adapter as _hybrid_adapter,
    )
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
        DSv4HybridAttention,
        DSv4HybridSelfAttention,
    )

    from verl.utils.prefix_tree.dsv41 import fused_indexer as _fused
    from verl.utils.prefix_tree.dsv41.loss import compute_dsv41_indexer_loss
    from verl.utils.prefix_tree.dsv41.prefix_attention import (
        prefix_of_packed_seq_params,
        prepare_prefix_attention,
        thd_layout_prefix,
        with_prefix_layout,
    )
    from verl.utils.prefix_tree.dsv41.prefix_rotary import apply_prefix_rope

    if getattr(DSv4HybridAttention, "_dsv41_prefix_tree_patched", False):
        return  # skip the double-patching

    # ------------------------------------------------------------------
    # 0. Layout construction: attach prefix metadata to marked PackedSeqParams.
    #    build_csa2_thd_layout is prebound by value in every stock consumer,
    #    including CSA2HybridAdapter.initial_state (HybridModel builds the
    #    layout before the first attention), so rebind it in each namespace.
    #    csa2_cuda_graph is not rebound: prefix batches reject CUDA graphs
    #    before any graph-captured layout can be built.
    # ------------------------------------------------------------------
    _orig_build_layout = _thd.build_csa2_thd_layout

    def _build_csa2_thd_layout(packed_seq_params, total_tokens, *, cp_group=None):
        layout = _orig_build_layout(packed_seq_params, total_tokens, cp_group=cp_group)
        prefix = prefix_of_packed_seq_params(packed_seq_params)
        if prefix is None:
            return layout
        return with_prefix_layout(layout, prefix, position_ids=prefix.position_ids)

    for module in (_thd, _csa2, _dsv4, _hybrid_adapter):
        module.build_csa2_thd_layout = _build_csa2_thd_layout

    _orig_for_compression = CSA2THDLayout.for_compression

    def _for_compression(self, ratio):
        base = _orig_for_compression(self, ratio)
        prefix = thd_layout_prefix(self)
        if prefix is None:
            return base
        if ratio != 2:
            raise ValueError('Prefix batches require ratio-two compression')
        positions = prefix.global_positions[base.source_indices[:, 0]].masked_fill(
            ~base.valid_groups, 0
        )
        return with_prefix_layout(base, prefix, position_ids=positions)

    CSA2THDLayout.for_compression = _for_compression

    _orig_validate_layout = CSA2THDLayout.validate_layout

    def _validate_layout(self, other):
        # Snapshotted prefixes also detect in-place mutation of the caller's
        # original metadata.
        if thd_layout_prefix(self) is not thd_layout_prefix(other):
            raise ValueError("CSA2 state cannot be reused with a different THD layout")
        _orig_validate_layout(self, other)

    CSA2THDLayout.validate_layout = _validate_layout

    # ------------------------------------------------------------------
    # 1. CP compression layout: tree-row positions for local compact groups.
    # ------------------------------------------------------------------
    _orig_build_cp_layout = _cp.build_csa2_cp_compression_layout

    def _build_csa2_cp_compression_layout(tokens, ratio, halo_rows):
        result = _orig_build_cp_layout(tokens, ratio, halo_rows)
        prefix = thd_layout_prefix(tokens)
        if prefix is None:
            return result
        # The local address includes the compressor halo, unlike verl's BFS offsets.
        local, begin = result.local, tokens.global_start
        first_rows = (local.source_indices[:, 0] + begin - halo_rows).masked_fill(
            ~local.valid_groups, 0
        )
        positions = prefix.global_positions[first_rows].masked_fill(~local.valid_groups, 0)
        return _cp.CSA2CPCompressionLayout(
            with_prefix_layout(local, prefix, position_ids=positions),
            result.global_layout,
            result.gather_indices,
        )

    _csa2.build_csa2_cp_compression_layout = _build_csa2_cp_compression_layout

    # ------------------------------------------------------------------
    # 2. Segmented RoPE: explicit tree-row positions for token/compressed rows.
    # ------------------------------------------------------------------
    _orig_apply_thd_rope = _csa2.apply_csa2_thd_rope

    def _apply_csa2_thd_rope(x, rotary_pos_emb, config, layout, cp_group):
        prefix = thd_layout_prefix(layout)
        if prefix is None:
            return _orig_apply_thd_rope(x, rotary_pos_emb, config, layout, cp_group)
        compressed = isinstance(layout, CSA2THDCompressionLayout)
        if (cp_group.size() if cp_group is not None else 1) != layout.cp_size:
            raise ValueError("CSA2 THD RoPE group must match its row layout")
        valid = layout.valid_groups if compressed else layout.valid_tokens
        if (
            x.ndim not in (3, 4)
            or x.shape[0] != valid.shape[0]
            or (x.ndim == 4 and x.shape[1] != 1)
        ):
            raise ValueError("CSA2 THD RoPE expects one row per token or compressed capacity slot.")
        if x.device != valid.device:
            raise ValueError("CSA2 THD RoPE input and layout must be on the same device.")
        mask = ~valid.reshape(-1, *([1] * (x.ndim - 1)))
        x = x.masked_fill(mask, 0)
        # All sequences can be shorter than the compression ratio. In that case
        # even a nonempty static capacity has no usable frequency-table entries.
        if x.shape[0] == 0 or layout.max_seqlen == 0 or layout.cu_seqlens_padded.numel() < 2:
            return x
        output = apply_prefix_rope(
            x,
            rotary_pos_emb,
            config,
            layout.position_ids,
            max_seqlen=prefix.max_seqlen,
            cp_group=cp_group,
        )
        return output.masked_fill(mask, 0)

    _csa2.apply_csa2_thd_rope = _apply_csa2_thd_rope

    # ------------------------------------------------------------------
    # 3. Native indexer objective: reader-weighted KL for shared query rows.
    # ------------------------------------------------------------------
    _csa2.compute_dsa_indexer_loss = compute_dsv41_indexer_loss

    # ------------------------------------------------------------------
    # 4. Fused sparse attention: path-mode (4) key addressing + multiplicity.
    # ------------------------------------------------------------------
    _orig_fused_sparse_attn = _csa2.fused_csa2_indexer_sparse_attn

    def _fused_csa2_indexer_sparse_attn(inputs, *args, **kwargs):
        prefix = (
            thd_layout_prefix(inputs.thd_layout)
            if inputs.thd_layout is not None
            else None
        )
        if prefix is None:
            return _orig_fused_sparse_attn(inputs, *args, **kwargs)
        return _fused.fused_dsv41_indexer_sparse_attn(inputs, *args, **kwargs)

    _csa2.fused_csa2_indexer_sparse_attn = _fused_csa2_indexer_sparse_attn

    # ------------------------------------------------------------------
    # 5. Prepared indexer inputs: prefix-aware mean divisor.
    # ------------------------------------------------------------------
    _orig_loss_divisor = _csa2_indexer.CSA2IndexerInputs.loss_divisor

    def _loss_divisor(self, calculate_per_token_loss):
        if not calculate_per_token_loss:
            prefix = thd_layout_prefix(self.thd_layout)
            if prefix is not None:
                return self.q.new_full((), prefix.expanded_count, dtype=torch.float32)
        return _orig_loss_divisor(self, calculate_per_token_loss)

    _csa2_indexer.CSA2IndexerInputs.loss_divisor = _loss_divisor

    # ------------------------------------------------------------------
    # 6. Indexer scoring: ancestry mask over per-span path groups.
    # ------------------------------------------------------------------
    _orig_score_projected = CSA2Indexer._score_projected

    def _score_projected(self, q, k, weights, *, candidates=None, thd_layout=None, compressed_layout=None):
        prefix = thd_layout_prefix(thd_layout)
        if prefix is None:
            return _orig_score_projected(
                self,
                q,
                k,
                weights,
                candidates=candidates,
                thd_layout=thd_layout,
                compressed_layout=compressed_layout,
            )
        scaled_weights = weights.float() * (self.head_dim**-0.5 * self.n_heads**-0.5)
        scores = torch.einsum("thd,cd->thc", q.float(), k.float()).relu()
        scores = (scores * scaled_weights.unsqueeze(-1)).sum(dim=1)
        return scores.masked_fill(~prefix.mask(k.shape[0], candidates), -torch.inf)

    CSA2Indexer._score_projected = _score_projected

    # ------------------------------------------------------------------
    # 7. Indexer selection: fused path-mode Top-K or the stock stable selector
    #    on ancestry-masked scores.
    # ------------------------------------------------------------------
    _orig_forward_with_scores = CSA2Indexer.forward_with_scores

    def _forward_with_scores(
        self,
        x,
        qr,
        latent,
        rotary_pos_emb,
        *,
        indexer_k=None,
        indexer_k_flat=None,
        candidates=None,
        thd_layout=None,
        compressed_layout=None,
        return_scores=False,
        return_candidates=False,
        return_loss_inputs=False,
        cp_group=None,
    ):
        prefix = thd_layout_prefix(thd_layout)
        if prefix is None:
            return _orig_forward_with_scores(
                self,
                x,
                qr,
                latent,
                rotary_pos_emb,
                indexer_k=indexer_k,
                indexer_k_flat=indexer_k_flat,
                candidates=candidates,
                thd_layout=thd_layout,
                compressed_layout=compressed_layout,
                return_scores=return_scores,
                return_candidates=return_candidates,
                return_loss_inputs=return_loss_inputs,
                cp_group=cp_group,
            )
        if self.precision == "mxfp8" and not self.use_fused_kernels:
            raise ValueError("CSA2 MXFP8 selection requires the fused indexer backend")
        if return_scores and return_loss_inputs:
            raise ValueError("Request either native scores or fused loss inputs")
        if (
            self.use_fused_kernels
            and candidates is not None
            and not isinstance(candidates, _csa2.CSA2CandidateBlocks)
        ):
            raise ValueError("Fused CSA2 Reindex requires compact candidate blocks")
        if thd_layout is not None and compressed_layout is None:
            compressed_layout = thd_layout.for_compression(self.compress_ratio)
        q, k, weights = self._project_inputs(
            x,
            qr,
            latent,
            rotary_pos_emb,
            indexer_k=indexer_k,
            thd_layout=thd_layout,
            compressed_layout=compressed_layout,
            cp_group=cp_group,
        )
        score_kwargs = dict(
            candidates=candidates, thd_layout=thd_layout, compressed_layout=compressed_layout
        )
        # A contiguous [start, end) key range cannot describe siblings. Use the
        # stock stable selector on ancestry-masked scores in the reference path.
        if self.precision != 'bf16':
            raise NotImplementedError('Prefix selection requires the BF16 indexer policy')
        if (
            self.use_fused_kernels
            and candidates is None
            and not (return_candidates or return_scores)
        ):
            indices = _fused.fused_prefix_topk(q, k, weights, thd_layout, self.topk)
            inputs = None
            if return_loss_inputs:
                inputs = _csa2.prepare_csa2_indexer_inputs(
                    q, k, weights, self.compress_ratio, **score_kwargs, k_flat=indexer_k_flat
                )
            return indices, inputs, None
        scores = self._score_projected(q, k, weights, **score_kwargs)
        blocks = None
        with torch.no_grad():
            indices = self.select_indices(scores)
            if return_candidates:
                paths = prefix.physical_groups()
                local_scores = scores.gather(1, paths.clamp_min(0)).masked_fill(
                    paths < 0, -torch.inf
                )
                blocks = _csa2.candidate_blocks_from_scores(
                    local_scores,
                    prefix.visible,
                    self.config.csa2_candidate_topk_blocks,
                    self.config.csa2_candidate_block_size,
                )
        return indices, scores if return_scores or return_loss_inputs else None, blocks

    CSA2Indexer.forward_with_scores = _forward_with_scores

    # ------------------------------------------------------------------
    # 8. Core attention: prefix windows address global BFS rows through a
    #    gathered rotated-KV view with SUM backward.
    # ------------------------------------------------------------------
    _orig_csa2_forward = CompressedSparseAttention2.forward

    def _csa2_forward(
        self,
        query,
        key,
        value,
        attention_mask,
        *,
        packed_seq_params=None,
        x,
        qr,
        boundary_hidden=None,
        boundary_kv=None,
        csa2_state=None,
        thd_layout=None,
    ):
        prefix = (
            thd_layout_prefix(thd_layout)
            if thd_layout is not None
            else prefix_of_packed_seq_params(packed_seq_params)
        )
        if prefix is None:
            return _orig_csa2_forward(
                self,
                query,
                key,
                value,
                attention_mask,
                packed_seq_params=packed_seq_params,
                x=x,
                qr=qr,
                boundary_hidden=boundary_hidden,
                boundary_kv=boundary_kv,
                csa2_state=csa2_state,
                thd_layout=thd_layout,
            )
        return _prefix_csa2_forward(
            self,
            query,
            key,
            value,
            attention_mask,
            packed_seq_params=packed_seq_params,
            x=x,
            qr=qr,
            boundary_hidden=boundary_hidden,
            boundary_kv=boundary_kv,
            csa2_state=csa2_state,
            thd_layout=thd_layout,
            prefix=prefix,
        )

    def _prefix_csa2_forward(
        self,
        query,
        key,
        value,
        attention_mask,
        *,
        packed_seq_params,
        x,
        qr,
        boundary_hidden,
        boundary_kv,
        csa2_state,
        thd_layout,
        prefix,
    ):
        cp_group = self.pg_collection.cp
        if packed_seq_params is not None and packed_seq_params.cp_group is not None:
            cp_group = packed_seq_params.cp_group
        cp_size = _csa2.get_pg_size(cp_group)
        if cp_size > 1:
            if (
                packed_seq_params is None
                or boundary_hidden is None
                or (
                    boundary_kv is None and prefix_of_packed_seq_params(packed_seq_params) is None
                )
            ):
                raise ValueError("CSA2 CP requires THD metadata and the DSv4 boundary exchange")
        elif boundary_hidden is not None or boundary_kv is not None:
            raise ValueError("CSA2 boundary tensors require a CP group larger than one")
        if packed_seq_params is None or packed_seq_params.qkv_format != "thd":
            raise NotImplementedError("CSA2 packed sequences require qkv_format='thd'.")
        if query.ndim != 3 or key.shape != (query.shape[0], 1, query.shape[-1]):
            raise ValueError("CSA2 THD expects query [T, heads, dim] and key [T, 1, dim].")
        if thd_layout is None:
            thd_layout = _csa2.build_csa2_thd_layout(
                packed_seq_params, query.shape[0], cp_group=cp_group
            )
        else:
            thd_layout.validate_compatible(packed_seq_params, query.shape[0], cp_group)
        prefix = thd_layout_prefix(thd_layout) or prefix
        # The DSv4 QKV wrapper returns packed qr without its dummy batch axis.
        if qr.ndim == 2:
            qr = qr.unsqueeze(1)
        if x.ndim != 3 or x.shape[:2] != (query.shape[0], 1) or qr.shape[:2] != x.shape[:2]:
            raise ValueError(
                "CSA2 THD hidden states and query latents must have shape [T, 1, dim]."
            )
        invalid = ~thd_layout.valid_tokens[:, None, None]
        query = query.masked_fill(invalid, 0)
        key = key.masked_fill(invalid, 0)
        x = x.masked_fill(invalid, 0)
        qr = qr.masked_fill(invalid, 0)
        if csa2_state is None:
            if self.compress_ratio and not self.is_kv_source:
                raise ValueError(
                    "CSA2 Reindex/Reuse requires an explicit csa2_state shared with its Full "
                    "owner for this forward."
                )
            csa2_state = CSA2State()
        csa2_state.validate_forward(self.layer_idx, query, thd_layout=thd_layout)
        use_indexer_loss = (
            self.training
            and torch.is_grad_enabled()
            and (self.config.dsa_indexer_loss_coeff or 0.0) > 0
        )
        # Window addresses are global BFS rows. A local left halo is not in
        # general the query's history. Gather rotated KV with SUM backward;
        # compression itself stays local using the standard raw-input halo.
        local = key.squeeze(-2)
        if cp_size > 1:
            local = _csa2.async_gather_from_sequence_parallel_region(
                local, group=cp_group
            ).wait()
        output, indexer_loss = self._forward_attention(
            query,
            local,
            prefix.window,
            x,
            qr,
            csa2_state,
            use_indexer_loss,
            boundary_hidden=boundary_hidden,
            cp_group=cp_group,
        )
        output = output.masked_fill(~thd_layout.valid_tokens[:, None], 0)
        if indexer_loss is not None:
            # The tracker averages microbatches, so report a token mean in either
            # reduction mode. Backward still receives the raw sum in per-token mode.
            logged_loss = indexer_loss.detach()
            if self.config.calculate_per_token_loss:
                logged_loss = logged_loss / prefix.expanded_count
            if not csa2_state.defer_indexer_loss:
                _csa2.DSAIndexerLossLoggingHelper.save_loss_to_tracker(
                    loss=logged_loss,
                    layer_number=self.layer_idx + 1,
                    num_layers=self.config.num_layers,
                    reduce_group=cp_group if cp_size > 1 else None,
                )
            if csa2_state.defer_indexer_loss:
                csa2_state.indexer_loss = indexer_loss
            else:
                output = _csa2.DSAIndexerLossAutoScaler.apply(output, indexer_loss)
        csa2_state.last_layer = self.layer_idx
        return output

    CompressedSparseAttention2.forward = _csa2_forward

    # ------------------------------------------------------------------
    # 9. Native (unfused) supervision: reader-weighted KL objective.
    # ------------------------------------------------------------------
    _orig_compute_indexer_loss = CompressedSparseAttention2._compute_indexer_loss

    def _compute_indexer_loss(
        self,
        query,
        local_kv,
        global_kv,
        window_indices,
        global_indices,
        scores,
        *,
        thd_layout=None,
    ):
        prefix = thd_layout_prefix(thd_layout)
        if prefix is None:
            return _orig_compute_indexer_loss(
                self,
                query,
                local_kv,
                global_kv,
                window_indices,
                global_indices,
                scores,
                thd_layout=thd_layout,
            )
        if isinstance(scores, _csa2_indexer.CSA2IndexerInputs):
            return _csa2.fused_csa2_indexer_loss(
                scores,
                query,
                local_kv,
                global_kv,
                self.attn_sink,
                window_indices,
                global_indices,
                self.softmax_scale,
                self.config.dsa_indexer_loss_coeff,
                self.config.dsa_indexer_use_sparse_loss,
                self.config.calculate_per_token_loss,
            )
        if scores.shape[-1] == 0 or query.shape[0] == 0:
            # No complete compression group: preserve zero gradients for the indexer.
            return scores.sum() * 0
        non_compressed_lse = _csa2._compute_unfused_csa_non_compressed_lse(
            query, local_kv, self.attn_sink, window_indices, self.softmax_scale
        )
        mask = torch.zeros_like(scores).masked_fill(torch.isneginf(scores), -torch.inf)
        num_heads = query.shape[1]
        scores = scores.unsqueeze(0)
        global_indices = global_indices.unsqueeze(0)
        query_valid_rows = thd_layout.valid_tokens
        is_cp = thd_layout.cp_size > 1
        loss = compute_dsv41_indexer_loss(
            # The shared helper adds masks in place; keep the scoring/selection tensor intact.
            scores.clone(),
            global_indices,
            query.detach(),
            global_kv.detach().unsqueeze(2).expand(-1, -1, num_heads, -1),
            self.softmax_scale,
            self.config.dsa_indexer_loss_coeff,
            self.config.dsa_indexer_use_sparse_loss,
            self.pg_collection,
            mask=mask,
            query_valid_rows=query_valid_rows,
            calculate_per_token_loss=self.config.calculate_per_token_loss or is_cp,
            non_compressed_lse=non_compressed_lse,
            query_multiplicity=prefix.multiplicity,
        )
        if is_cp and not self.config.calculate_per_token_loss:
            return loss / prefix.expanded_count
        return loss

    CompressedSparseAttention2._compute_indexer_loss = _compute_indexer_loss

    # ------------------------------------------------------------------
    # 10. DSv4.1 hybrid attention forward: accept prefix_batch directly or a
    #     marked PackedSeqParams threaded through the stock model boundary.
    # ------------------------------------------------------------------
    _orig_dsv4_forward = DSv4HybridAttention.forward

    def _dsv4_forward(
        self,
        hidden_states,
        attention_mask,
        key_value_states=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        position_ids=None,
        sequence_len_offset=None,
        *,
        inference_params=None,
        csa2_state=None,
        prefix_batch=None,
    ):
        prefix = None
        if prefix_batch is not None:
            if self.config.enable_cuda_graph or self.config.cuda_graph_impl != 'none':
                raise ValueError('The CSA2 CUDA graph codec does not transport prefix batches')
            if self.config.dsv4_version != 'v4.1' or self._dsv4_compress_ratio != 2:
                raise ValueError('Prefix batches require DSv4.1 ratio-2 CSA2')
            if packed_seq_params is not None:
                raise ValueError('Provide either prefix_batch or packed_seq_params, not both')
            packed_seq_params = prepare_prefix_attention(
                prefix_batch, hidden_states, self.config.csa_window_size, self.pg_collection.cp
            )
            prefix = prefix_of_packed_seq_params(packed_seq_params)
        elif packed_seq_params is not None:
            prefix = prefix_of_packed_seq_params(packed_seq_params)
            if prefix is not None:
                if self.config.enable_cuda_graph or self.config.cuda_graph_impl != 'none':
                    raise ValueError('The CSA2 CUDA graph codec does not transport prefix batches')
                if self.config.dsv4_version != 'v4.1' or self._dsv4_compress_ratio != 2:
                    raise ValueError('Prefix batches require DSv4.1 ratio-2 CSA2')
                # Deferred row-shape check for marked params built at the model
                # boundary with a bare device.
                if hidden_states.shape[:2] != (prefix.position_ids.shape[0], 1):
                    raise ValueError('Expected one local hidden row per assigned prefix token')
        if prefix is None:
            return _orig_dsv4_forward(
                self,
                hidden_states,
                attention_mask,
                key_value_states,
                inference_context,
                rotary_pos_emb,
                rotary_pos_cos,
                rotary_pos_sin,
                rotary_pos_cos_sin,
                attention_bias,
                packed_seq_params,
                position_ids,
                sequence_len_offset,
                inference_params=inference_params,
                csa2_state=csa2_state,
            )
        assert (
            rotary_pos_emb is None
        ), "Rotary position embeddings should not be passed into DSv4HybridAttention."
        assert (
            attention_bias is None
        ), "Attention bias should not be passed into DSv4HybridAttention."
        assert (
            rotary_pos_cos is None and rotary_pos_sin is None
        ), "DSv4HybridAttention does not support Flash Decoding"
        assert (
            not rotary_pos_cos_sin
        ), "Flash-infer rope has not been tested with DSv4HybridAttention."
        return _prefix_dsv4_forward(
            self,
            hidden_states,
            attention_mask,
            key_value_states=key_value_states,
            inference_context=inference_context,
            packed_seq_params=packed_seq_params,
            position_ids=position_ids,
            inference_params=inference_params,
            csa2_state=csa2_state,
            prefix=prefix,
        )

    def _prefix_dsv4_forward(
        self,
        hidden_states,
        attention_mask,
        *,
        key_value_states,
        inference_context,
        packed_seq_params,
        position_ids,
        inference_params,
        csa2_state,
        prefix,
    ):
        assert (
            inference_context is None and inference_params is None
        ), "Inference is not supported for DSv4HybridAttention."
        # Select this microbatch's dynamic CP group. QKV captures it explicitly
        # for recompute; the rest of this forward reads it from pg_collection.
        # Restore the static group before returning.
        _orig_cp_group = self.pg_collection.cp
        cp_group = _orig_cp_group
        if packed_seq_params.local_cp_size is not None or (
            self.config.dsv4_version == "v4.1" and packed_seq_params.cp_group is not None
        ):
            assert packed_seq_params.cp_group is not None, "cp_group must be set in dynamic-cp mode"
            cp_group = packed_seq_params.cp_group

        cp_size = cp_group.size()
        use_thd_cp = cp_size > 1
        if use_thd_cp and packed_seq_params.cp_partition_mode != "contiguous":
            raise ValueError("DSv4 THD CP requires a contiguous CP partition.")

        thd_layout = None
        if use_thd_cp:
            thd_layout = _dsv4.build_csa2_thd_layout(
                packed_seq_params, hidden_states.shape[0], cp_group=cp_group
            )
            # Clear logical padding before projections and boundary exchange;
            # masking projected outputs alone can leave NaN weight gradients.
            hidden_states = hidden_states.masked_fill(~thd_layout.valid_tokens[:, None, None], 0)

        self.pg_collection.cp = cp_group
        boundary_hidden = None
        if use_thd_cp:
            boundary_hidden = _dsv4.cp_utils.exchange_cp_boundary_hidden(
                hidden_states,
                self._dsv4_compress_ratio,
                self.config.csa_window_size,
                self.pg_collection.cp,
            )

        # =====================
        # Query, Key, and Value
        # =====================
        qkv = self.get_query_key_value_tensors(
            hidden_states,
            key_value_states,
            position_ids,
            packed_seq_params,
            inference_context=inference_context,
            # Prefix mode gathers rotated boundary KV inside core attention
            # for CP; boundary_hidden is still passed to core below for the
            # compressor.
            boundary_hidden=None,
            prefix=prefix,
        )
        query, key, value, q_compressed, kv_compressed = qkv

        # TODO: Currently, TE can only accept contiguous tensors for MLA
        query = query.contiguous()
        key = key.contiguous()
        value = value.contiguous()

        # ==================================
        # core attention computation
        # ==================================
        core_attn_manager = _dsv4.off_interface(
            self.offload_core_attention and self.training, query, "core_attn"
        )
        with core_attn_manager as query:
            core_attn_out = self.core_attention(
                query,
                key,
                value,
                attention_mask,
                packed_seq_params=packed_seq_params,
                x=hidden_states,
                qr=q_compressed,
                boundary_hidden=boundary_hidden,
                boundary_kv=None,
                **({"csa2_state": csa2_state} if csa2_state is not None else {}),
                **({"thd_layout": thd_layout} if thd_layout is not None else {}),
            )
        core_attn_out = core_attn_manager.group_offload(
            core_attn_out, forced_released_tensors=[query, key, value]
        )

        # reshape to same output shape as unpacked case
        # (t, np, hn) -> (t, b=1, h=np*hn)
        core_attn_out = core_attn_out.reshape(
            core_attn_out.size(0), 1, self.query_projection_size
        )

        if self.qkv_up_checkpoint is not None:
            self.qkv_up_checkpoint.discard_output_and_register_recompute(core_attn_out)
            self.qkv_up_checkpoint = None

        # CSA applies inverse RoPE inside core attention; CSA2 still returns
        # unrotated output and needs its original output rotation here.
        output_heads = core_attn_out.view(
            *core_attn_out.shape[:2],
            self.num_attention_heads_per_partition,
            self.config.v_head_dim,
        )
        core_attn_out = apply_prefix_rope(
            output_heads,
            self.rotary_pos_emb,
            self.config,
            prefix.position_ids,
            max_seqlen=prefix.max_seqlen,
            cp_group=cp_group,
            inverse=True,
        ).view_as(core_attn_out)

        # Grouped output
        core_attn_out = core_attn_out.view(
            core_attn_out.size(0),
            core_attn_out.size(1),
            self.o_local_groups,
            self.query_projection_size // self.o_local_groups,
        )
        wo_a_weight = self.linear_o_group_proj.view(
            self.o_local_groups, self.config.o_lora_rank, -1
        )
        core_attn_out = torch.einsum("...gd,grd->...gr", core_attn_out, wo_a_weight)
        core_attn_out = core_attn_out.reshape(
            *core_attn_out.shape[:-2], self.o_local_groups * self.config.o_lora_rank
        )

        # =================
        # Output. [sq, b, h]
        # =================
        attn_proj_manager = _dsv4.off_interface(self.offload_attn_proj, core_attn_out, "attn_proj")
        with attn_proj_manager as core_attn_out:
            output, bias = self.linear_proj(core_attn_out)
        output = attn_proj_manager.group_offload(output, forced_released_tensors=[core_attn_out])

        self.pg_collection.cp = _orig_cp_group
        return output, bias

    DSv4HybridAttention.forward = _dsv4_forward

    # ------------------------------------------------------------------
    # 11. QKV projection: explicit tree-row RoPE on query and shared KV.
    # ------------------------------------------------------------------
    _orig_get_qkv = DSv4HybridSelfAttention.get_query_key_value_tensors

    def _get_query_key_value_tensors(
        self,
        hidden_states,
        key_value_states=None,
        position_ids=None,
        packed_seq_params=None,
        inference_context=None,
        *,
        inference_params=None,
        boundary_hidden=None,
        prefix=None,
    ):
        if prefix is None:
            return _orig_get_qkv(
                self,
                hidden_states,
                key_value_states,
                position_ids,
                packed_seq_params,
                inference_context,
                inference_params=inference_params,
                boundary_hidden=boundary_hidden,
            )
        return _prefix_get_qkv(
            self,
            hidden_states,
            key_value_states,
            position_ids,
            packed_seq_params,
            inference_context,
            inference_params=inference_params,
            prefix=prefix,
        )

    def _prefix_get_qkv(
        self,
        hidden_states,
        key_value_states=None,
        position_ids=None,
        packed_seq_params=None,
        inference_context=None,
        *,
        inference_params,
        prefix,
    ):
        assert (
            hidden_states.ndim == 3
        ), f"hidden_states should be 3D, [s, b, n*h], got {hidden_states.ndim}D"
        assert (
            inference_context is None and inference_params is None
        ), "Inference is not supported for DSv4HybridSelfAttention."

        # =========================================
        # QKV down projection and layernorm
        # =========================================
        # q_compressed: [s, b, q_lora_rank]
        q_compressed, _ = self.linear_q_down_proj(hidden_states)

        # Despite their legacy names, these are hidden-state inputs to linear_kv_proj;
        # DSv4's actual compressed KV is produced later by the CSA compressor.
        kv_compressed = hidden_states
        if packed_seq_params is not None:
            # If sequence packing, TE expect [t, h, d] shaped qkv input.
            q_compressed = q_compressed.squeeze(1)
            kv_compressed = kv_compressed.squeeze(1)

        # =========================================
        # Apply norm
        # =========================================
        if self.config.q_lora_rank is not None:
            # q_compressed: [num_tokens, q_lora_rank]
            q_compressed = _dsv4.apply_module(self.q_layernorm)(q_compressed)

        # =========================================
        # QKV up projection and RoPE apply
        # =========================================
        def qkv_up_proj_and_rope_apply(
            q_compressed, kv_compressed, k_pos_emb, rotary_pos_emb, cp_group
        ):
            # q_compressed: [num_tokens, q_lora_rank]
            # q: [num_tokens, n * (qk_head_dim + qk_pos_emb_head_dim)]
            q, _ = self.linear_q_up_proj(q_compressed)

            # q: [num_tokens, n, q_head_dim]
            q = q.view(
                *q.size()[:-1], self.num_attention_heads_per_partition, self.q_head_dim
            )
            if self.config.dsv4_version == "v4":
                q = _dsv4._q_rms_norm(q, self.config.layernorm_epsilon)

            kv, _ = self.linear_kv_proj(kv_compressed)
            kv = self.kv_layernorm(kv)

            # Reuse the layer-owned cache with explicit positions inside the closure.
            # The CP compressor still uses boundary_hidden, but windows gather
            # rotated KV directly. Never assign RoPE positions to a synthetic halo.
            query = apply_prefix_rope(
                q,
                self.rotary_pos_emb,
                self.config,
                prefix.position_ids,
                max_seqlen=prefix.max_seqlen,
                cp_group=cp_group,
            )
            kv = apply_prefix_rope(
                kv.unsqueeze(-2),
                self.rotary_pos_emb,
                self.config,
                prefix.position_ids,
                max_seqlen=prefix.max_seqlen,
                cp_group=cp_group,
            )
            key = value = kv

            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()
            return query, key, value

        if self.recompute_up_proj and self.training and torch.is_grad_enabled():
            quantization = self.config.fp8 or self.config.fp4
            self.qkv_up_checkpoint = _dsv4.tensor_parallel.CheckpointWithoutOutput(
                fp8=quantization
            )
            query, key, value = self.qkv_up_checkpoint.checkpoint(
                qkv_up_proj_and_rope_apply,
                q_compressed,
                kv_compressed,
                None,
                None,
                self.pg_collection.cp,
            )
        else:
            query, key, value = qkv_up_proj_and_rope_apply(
                q_compressed, kv_compressed, None, None, self.pg_collection.cp
            )
        return query, key, value, q_compressed, kv_compressed

    DSv4HybridSelfAttention.get_query_key_value_tensors = _get_query_key_value_tensors

    DSv4HybridAttention._dsv41_prefix_tree_patched = True
