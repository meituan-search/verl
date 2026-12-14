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
"""Thin glue for the DSv4.1 CSA2 ratio-two prefix-tree path in the real verl
worker forward entry points.

Opt-in only. Enable with ``model_config.use_prefix_tree = True`` and
``model_config.prefix_tree_attention = "dsv41"`` (a new value of the existing
string field; the default ``"magi"`` and all non-tree behavior are unchanged).
``verl/models/mcore/model_forward.py`` (unfused) and
``verl/models/mcore/model_forward_fused.py`` (fused) dispatch to this module;
``verl/workers/engine/megatron/transformer_impl.py`` applies the DSv4.1
attention patch instead of the MAGI patch at engine init.

Division of labor (see ``verl/utils/prefix_tree/README.md``):

* verl (stock, reused unchanged): global trie build, per-microbatch
  ``PrefixSubTrie`` (``dynamic.prepare_prefix_tree_micro_batches``), per-reader
  labels/restoration/LCE machinery and all non-tree behavior.
* ``verl.utils.prefix_tree.dsv41`` (DSv4.1 CSA2 sparse-attention port):
  ``apply_dsv41_prefix_tree_patch`` (per-model activation and fail-closed layer
  checks), ``build_prefix_batch`` (pair-aligned packing, no MAGI/flex key),
  ``restore_prefix_output`` (FP32 reader-sum restore), ``prefix_logprobs``
  (CP-aware LCE) and ``prepare_prefix_attention`` (model-boundary PackedSeqParams).
* this module: worker-path glue only. It builds the batch through the dsv41
  package, hands prepared prefix metadata to the model boundary via the stock
  ``packed_seq_params`` kwarg (stock mcore threads it; stock TransformerBlock
  keeps its V4.1 cross-layer state; no global mutable state, no generic rope
  ``_pids``), and restores packed outputs to per-sample nested tensors.

Fail-closed contract: when ``prefix_tree_attention == "dsv41"`` is requested,
this module raises on any unsupported mode instead of silently routing the
tree through dense MAGI/flex or the standard path. It never falls back.
"""

from __future__ import annotations

import functools
import logging as _log
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from verl.utils.megatron_utils import unwrap_model
from verl.utils.model import CausalLMOutputForPPO
from verl.utils.prefix_tree.forward import _unpack_nested_to_list
from verl.utils.prefix_tree.magi import strip_prefix_tree_args

_logger = _log.getLogger(__name__)

DSV41_ATTENTION = "dsv41"
"""Value of ``prefix_tree_attention`` that selects this path."""

DSV41_LOCAL_ALIGNMENT = 256
"""Storage-only row alignment for the packed prefix batch (GEMM tile geometry).

Passed to ``build_prefix_batch``; never enters span prefixes, labels or loss."""


@dataclass(frozen=True)
class Dsv41TreeCtx:
    """Forward context returned by :func:`prepare_dsv41`.

    Mirrors the stock ``TreeForwardCtx`` fields used by
    ``model_forward.gptmodel_forward_model_engine`` (``input_ids`` /
    ``position_ids`` / ``pb``) plus ``packed_seq_params``: the prepared
    PackedSeqParams carrying the prefix metadata into the model boundary.
    """

    pb: object  # PrefixTreeMagiBatch from verl.utils.prefix_tree.dsv41
    input_ids: Tensor  # CP-local slice of the padded tree-packed tokens, (1, T_local)
    position_ids: Tensor  # CP-local slice of the packed position ids, (1, T_local)
    packed_seq_params: object  # stock PackedSeqParams with prefix metadata attached
    model: object
    attention: str = DSV41_ATTENTION  # dispatch marker read by model_forward


def _import_dsv41_runtime():
    """Import the DSv4.1 CSA2 port package or fail closed with a clear error."""
    try:
        from verl.utils.prefix_tree import dsv41
    except ImportError as exc:
        raise RuntimeError(
            "prefix_tree_attention='dsv41' requires the verl.utils.prefix_tree.dsv41 "
            "package (DSv4.1 CSA2 ratio-two sparse-attention port). Refusing to fall "
            "back to MAGI/flex or the standard path; port the package or select "
            "prefix_tree_attention='magi'/'flex' explicitly."
        ) from exc
    return dsv41


def _mpu():
    """Return megatron parallel_state when initialized, else None (CPU unit tests).

    Only a genuinely absent ``megatron`` package yields None; if megatron is
    installed (or stubbed by tests) its real import errors propagate instead of
    being swallowed.
    """
    import importlib.util

    try:
        spec = importlib.util.find_spec("megatron")
    except ValueError:
        # Present in sys.modules without a spec (unit-test stub): import it.
        spec = True
    if spec is None:
        return None
    from megatron.core import parallel_state as mpu

    return mpu if mpu.is_initialized() else None


def _cp_info() -> tuple[int, int, object]:
    """(cp_size, cp_rank, cp_group) from the initialized Megatron state; CP1 defaults."""
    mpu = _mpu()
    if mpu is None:
        return 1, 0, None
    return (
        mpu.get_context_parallel_world_size(),
        mpu.get_context_parallel_rank(),
        mpu.get_context_parallel_group(),
    )


def _require_static_cp1_tp() -> None:
    """Fail closed on TP>1 or dynamic CP: the port supports static contiguous CP only."""
    mpu = _mpu()
    if mpu is None:
        return
    tp_size = mpu.get_tensor_model_parallel_world_size()
    if tp_size != 1:
        raise RuntimeError(
            "prefix_tree dsv41 requires TP=1 (native DSv4.1 CSA2 ratio-two port; fail closed) "
            f"but tensor_model_parallel_world_size={tp_size}."
        )


def _gather_global_logits(logits_flat: Tensor, cp_group) -> Tensor:
    """Concatenate per-rank local logits into the full packed order (contiguous CP).

    Graph-connected gather with ``tensor_parallel_output_grad=False``: forward
    all-gathers rank-major (= the contiguous static partition), backward splits
    so each rank keeps its own slice with no communication. This is correct
    because every CP rank restores the same per-sample outputs from the same
    global logits and applies the same loss (replicated, symmetric backward);
    an all-reduce-style gather would count the gradient CP-world-fold.
    """
    from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

    return gather_from_sequence_parallel_region(logits_flat, tensor_parallel_output_grad=False, group=cp_group)


def _csa_window_size(model) -> int:
    """V4.1 CSA2 model-config validation (fail early); returns csa_window_size.

    The dsv41 patch repeats the full per-layer checks at activation; these
    config-level checks only fail faster with clear messages: unsupported
    configured version and mixed compress ratios are rejected here.
    """
    config = unwrap_model(model).config
    if getattr(config, "experimental_attention_variant", None) != "dsv4_hybrid":
        raise RuntimeError(
            "prefix_tree_attention='dsv41' requires a model with "
            "experimental_attention_variant='dsv4_hybrid' (DSv4.1 CSA2); refusing to "
            "run the tree through any other attention stack."
        )
    version = getattr(config, "dsv4_version", None)
    if version is not None and version != "v4.1":
        raise RuntimeError(
            f"prefix_tree_attention='dsv41' requires dsv4_version='v4.1' (native "
            f"ratio-two CSA2); configured dsv4_version={version!r} (fail closed)."
        )
    ratios = getattr(config, "csa_compress_ratios", None)
    if ratios is not None and any(r != 2 for r in ratios):
        raise RuntimeError(
            "prefix_tree_attention='dsv41' supports native ratio-2 only; configured "
            f"csa_compress_ratios={list(ratios)!r} mixes unsupported ratios (fail closed)."
        )
    window = getattr(config, "csa_window_size", None)
    if not isinstance(window, int) or window < 1:
        raise RuntimeError("dsv41: model config is missing a valid csa_window_size")
    return window


def _local_padding_mask(pb, cp_size: int, cp_rank: int, device) -> Tensor:
    """Local padding mask, bool [1, T_local], True on this rank's padded rows.

    Same construction as the CSA2 bench: global packed position
    ``cp_rank * T_local + i >= real_tokens`` marks storage-only padding. Both
    stock GPTModel and HybridModel accept ``padding_mask``; the patched layer
    uses the actual CP tail, never a padded pair.
    """
    total = pb.tree_packed_input_ids.numel()
    if total % cp_size:
        raise RuntimeError(f"dsv41: padded prefix batch ({total} tokens) is not divisible by CP size {cp_size}")
    local = total // cp_size
    positions = torch.arange(local, device=device) + cp_rank * local
    return (positions >= pb.real_tokens).unsqueeze(0)


def _max_position_embeddings(model) -> Optional[int]:
    """Rotary table bound from the model config, if known (avoids device-to-host max)."""
    return getattr(unwrap_model(model).config, "max_position_embeddings", None)


def prepare_dsv41(
    model,
    input_ids,
    logits_processor_args,
    model_kwargs,
    *,
    vision_model: bool = False,
    mtp_enable_train: bool = False,
) -> Dsv41TreeCtx:
    """DSv4.1 counterpart of ``forward.prepare_prefix_tree``; fails closed.

    Builds the pair-aligned prefix batch through the dsv41 package from the
    per-microbatch subtrie (reused, never rebuilt), slices each CP rank's
    contiguous local tokens, prepares the PackedSeqParams that carries the
    prefix metadata to the model boundary via the stock kwarg, and merges the
    local ``padding_mask`` into *model_kwargs* in place (like
    ``prepare_prefix_tree`` merges its attention kwargs).
    """
    if vision_model or mtp_enable_train:
        raise RuntimeError(
            "prefix_tree dsv41: vision models and MTP are not supported (fail closed); "
            "disable use_prefix_tree or use prefix_tree_attention='magi'/'flex'."
        )
    args = logits_processor_args or {}
    subtrie = args.get("prefix_tree_subtree")
    if subtrie is None:
        raise RuntimeError(
            "dsv41: prefix_tree_subtree is missing — the global trie was not built or "
            "did not survive dispatch (build_global_trie on the driver). Refusing the "
            "per-microbatch rebuild fallback."
        )

    dsv41 = _import_dsv41_runtime()
    _require_static_cp1_tp()
    window = _csa_window_size(model)  # fail early on unsupported version / mixed ratios

    samples = _unpack_nested_to_list(input_ids, mask=args.get("loss_mask"))
    if not samples:
        raise RuntimeError("dsv41: empty prefix-tree microbatch")
    position_ids_by_sample = _unpack_nested_to_list(args.get("position_ids"), mask=args.get("loss_mask"))

    cp_size, cp_rank, cp_group = _cp_info()
    pb = dsv41.build_prefix_batch(
        samples,
        subtrie,
        position_ids_by_sample,
        cp_size=cp_size,
        max_position_embeddings=_max_position_embeddings(model),
        local_alignment=DSV41_LOCAL_ALIGNMENT,
    )

    # Each CP rank embeds only its contiguous local chunk of the padded batch
    # (static contiguous partition; build_prefix_batch pads to cp-divisible).
    # CP1: the whole padded tensor.
    local_input_ids = pb.tree_packed_input_ids.chunk(cp_size)[cp_rank].unsqueeze(0)
    local_position_ids = pb.tree_packed_position_ids.chunk(cp_size)[cp_rank].unsqueeze(0)

    # Prefix metadata enters the model boundary here: an ordinary PackedSeqParams
    # marked with the prefix layout (``._csa2_prefix``) — the seam stock mcore
    # already threads (HybridModel -> adapter.initial_state -> layers ->
    # DSv4HybridAttention). No custom model-forward kwargs, no global mutable
    # state, no rope ``_pids``; V4.1 layer-specific YaRN reads explicit prefix
    # positions inside the patched layer.
    packed = dsv41.prepare_prefix_attention(
        pb,
        local_input_ids.device,
        window,
        cp_group,
    )

    # Local padding mask (bool [1, T_local], True on padded rows) rides the
    # stock padding_mask kwarg on every model route; the patched layer masks
    # the actual CP tail. Dynamic-CP router masks never reach here (dynamic CP
    # fails closed earlier).
    if "padding_mask" in (model_kwargs or {}):
        raise RuntimeError("dsv41: unexpected pre-existing padding_mask in model_kwargs")
    model_kwargs["padding_mask"] = _local_padding_mask(pb, cp_size, cp_rank, local_input_ids.device)

    # The dsv41 build path (prototype bridge) does not set per_sample_labels
    # (stock magi.build_prefix_tree_micro_batch does). Set them exactly once
    # from the rolled input tokens, in original sample order — restoration
    # indexes by sample_idx, so a permuted leaf_to_sample stays consistent.
    if pb.per_sample_labels is None:
        pb.per_sample_labels = [torch.cat([s[1:], torch.zeros(1, dtype=s.dtype, device=s.device)]) for s in samples]

    strip_prefix_tree_args(logits_processor_args)
    return Dsv41TreeCtx(
        pb=pb,
        input_ids=local_input_ids,
        position_ids=local_position_ids,
        packed_seq_params=packed,
        model=model,
    )


def dsv41_tree_post_processing(ctx, output_orig, logits_processor, logits_processor_args, post_process):
    """DSv4.1 counterpart of ``forward.tree_post_processing`` (unfused restore).

    Gathers this CP rank's local logits into full packed order (contiguous
    static partition, graph-connected split-backward gather), strips alignment
    padding, restores per-reader through the dsv41 package's
    ``restore_prefix_output`` (FP32 reader-sum, rounded once at the boundary of
    the shared row — the BF16-validated path), then runs verl's
    ``logits_processor`` per sample with the sample's rolled labels. No MAGI
    undispatch — the partition is contiguous.
    """
    if ctx is None:
        return output_orig

    if not post_process or logits_processor is None:
        return output_orig.permute(1, 0, 2) if output_orig.dim() == 3 and output_orig.shape[0] != 1 else output_orig

    # Normalize to flat (T_local, vocab) in packed order.
    if output_orig.dim() == 3 and output_orig.shape[0] == 1:
        logits_flat = output_orig.squeeze(0)
    elif output_orig.dim() == 3:
        logits_flat = output_orig.permute(1, 0, 2).squeeze(0)
    else:
        logits_flat = output_orig.reshape(-1, output_orig.shape[-1])

    # Contiguous CP gather (graph-connected, split backward): rank r owns the
    # padded rows [r*T_local, (r+1)*T_local); every rank applies the same loss.
    cp_size, _cp_rank, cp_group = _cp_info()
    if cp_size > 1:
        if cp_group is None:
            raise RuntimeError("dsv41: CP>1 but no initialized context-parallel group")
        logits_flat = _gather_global_logits(logits_flat, cp_group)

    dsv41 = _import_dsv41_runtime()
    restored = dsv41.restore_prefix_output(logits_flat[: ctx.pb.real_tokens], ctx.pb)
    return _per_sample_outputs(restored, ctx.pb, logits_processor, logits_processor_args or {})


def _per_sample_outputs(restored, pt_batch, logits_processor, orig_args):
    """Run verl's ``logits_processor`` over per-sample restored logits.

    ``restored`` is the nested per-sample tensor from
    ``restore_prefix_output`` (one row per sample, original sample order);
    labels come from ``per_sample_labels`` (set once in ``prepare_dsv41``), so
    shared boundary tokens are scored against each reader's own next token.
    """
    _EXCLUDED = ("label", "temperature", "loss_mask", "use_prefix_tree", "position_ids")
    flat_args = {k: v for k, v in orig_args.items() if k not in _EXCLUDED}
    temperature = orig_args.get("temperature")
    temp_is_nested = isinstance(temperature, torch.Tensor) and temperature.is_nested
    n = restored.size(0)
    if n != len(pt_batch.per_sample_labels):
        raise RuntimeError(f"dsv41: restored {n} samples but have {len(pt_batch.per_sample_labels)} per-sample labels")
    outputs: dict[str, list] = {}
    for sample_idx in range(n):
        # Clone the reader logits: verl's _lm_head_logits_processor divides the
        # logits IN PLACE (logits.div_(temperature), transformer_impl), and the
        # nested rows are views into one restored buffer — the clone gives each
        # reader an independent version counter instead of bumping a shared one.
        # This mirrors the stock magi path, whose per-reader torch.cat already
        # yields fresh tensors. The clone is differentiable, so reader gradients
        # still flow back through the FP32 reader-sum restore.
        sample_logits = restored[sample_idx].unsqueeze(1).clone()  # (len, 1, vocab)
        sample_label = pt_batch.per_sample_labels[sample_idx].unsqueeze(1)  # (len, 1)
        # Same per-token temperature contract as forward._restore_per_sample_logits.
        if temp_is_nested:
            t = temperature[sample_idx].unsqueeze(1).clone()
        elif isinstance(temperature, torch.Tensor):
            t = temperature.new_full((sample_logits.shape[0], 1), float(temperature.flatten()[0]))
        else:
            t = sample_logits.new_full((sample_logits.shape[0], 1), 1.0 if temperature is None else float(temperature))
        out = logits_processor(sample_logits, label=sample_label, temperature=t, **flat_args)
        for key, val in out.items():
            if isinstance(val, torch.Tensor):
                outputs.setdefault(key, []).append(val.reshape(-1))
    result = {}
    for key, vals in outputs.items():
        if len(vals) != n:
            continue
        result[key] = torch.nested.as_nested_tensor(vals, layout=torch.jagged)
    return result


@dataclass
class Dsv41OutputProcessorContext:
    """Context passed through Megatron's output-processor hook for the dsv41 fused path."""

    pb: object
    temperature: float
    cp_group: object


def dsv41_output_processor(
    *,
    hidden_states,
    output_layer,
    output_weight,
    labels,
    context: Dsv41OutputProcessorContext,
    config,
    **kwargs,
):
    """Fused DSv4.1 LCE at Megatron's postprocess boundary.

    Delegates to the dsv41 package's ``prefix_logprobs`` (CP-aware LCE with the
    per-reader boundary patch and restoration); labels come from the prefix
    batch, not the model call.
    """
    dsv41 = _import_dsv41_runtime()
    # Megatron passes the shared embedding as output_weight for tied models;
    # untied models keep the weight on output_layer.
    weight = output_weight if output_weight is not None else output_layer.weight

    logprobs, entropy = dsv41.prefix_logprobs(
        hidden_states,
        weight,
        context.pb,
        config,
        cp_group=context.cp_group,
        temperature=context.temperature,
    )

    output = CausalLMOutputForPPO(
        loss=None,
        logits=None,
        past_key_values=None,
        hidden_states=hidden_states,
        attentions=None,
    )
    output.log_probs = logprobs
    output.entropy = entropy
    return output


def _logits_logprob_processor(sample_logits, *, label, temperature, calculate_entropy=False, **_):
    """Normal-logits processor for hook-less models: log P(label) (+ entropy).

    ``_per_sample_outputs`` calls this per reader with the reader's own rolled
    labels (``per_sample_labels``) and per-token temperature, so shared boundary
    tokens are scored against each reader's own next token.
    """
    logits = sample_logits.squeeze(1).float()  # (len, vocab)
    t = (
        temperature.reshape(-1, 1).float()
        if isinstance(temperature, torch.Tensor)
        else torch.full((logits.shape[0], 1), 1.0 if temperature is None else float(temperature), device=logits.device)
    )
    logp = torch.log_softmax(logits / t, dim=-1)
    out = {"log_probs": logp.gather(-1, label.long()).reshape(-1)}
    if calculate_entropy:
        out["entropy"] = -(logp.exp() * logp).sum(dim=-1)
    return out


def run_fused_dsv41(
    model,
    input_ids,
    logits_processor_args,
    labels,
    temperature,
    calculate_entropy,
    *,
    vision_model: bool = False,
    has_vision_data: bool = False,
):
    """Fused-path entry for dsv41 (mirror of ``forward.run_fused_prefix_tree``).

    Unlike the MAGI/flex entry this never returns ``None`` to signal fallback:
    the dsv41 path is opt-in and fails closed on every unsupported mode.

    Model hook validation: the LCE route uses Megatron's native
    ``output_processor`` hook. Stock ``GPTModel.forward`` accepts it, but stock
    ``HybridModel.forward`` does not — so the hook is validated explicitly via
    the forward signature (the same check ``patch_fused_forward`` caches as the
    fused-forward mode). Hook-less models take the safe alternate: the normal
    logits path (materialized local logits, CP gather, per-reader restore);
    no LCE, no mixed-stack assumptions.
    """
    if vision_model and has_vision_data:
        raise RuntimeError(
            "prefix_tree dsv41: vision inputs are not supported (fail closed); "
            "disable use_prefix_tree or use prefix_tree_attention='magi'/'flex'."
        )

    ctx = prepare_dsv41(model, input_ids, logits_processor_args, {}, vision_model=vision_model)
    pb = ctx.pb

    # unwrap for signature/flag inspection only; the model is INVOKED through
    # the wrapped module so DDP/float16 wrappers and forward hooks stay in the
    # call path (stock mcore kwargs: padding_mask, packed_seq_params).
    m = unwrap_model(model)
    post_process = m.post_process

    from verl.models.mcore.model_forward_fused import _supports_output_processor_hook

    if _supports_output_processor_hook(m):
        _cp_size, _cp_rank, cp_group = _cp_info()
        padding_mask = _local_padding_mask(pb, _cp_size, _cp_rank, ctx.input_ids.device)

        # Route through the stock model forward with the output-processor hook;
        # prefix metadata rides the prepared PackedSeqParams (stock kwarg), so the
        # model call itself stays on stock signatures. V4.1 positions are
        # layer-specific YaRN read by the patched layer from the prefix metadata.
        output_orig = model(
            input_ids=ctx.input_ids,
            attention_mask=None,
            position_ids=None,
            packed_seq_params=ctx.packed_seq_params,
            padding_mask=padding_mask,
            labels=None,
            output_processor=dsv41_output_processor,
            output_processor_context=Dsv41OutputProcessorContext(
                pb=pb,
                temperature=float(temperature),
                cp_group=cp_group,
            ),
        )

        if not post_process:
            return output_orig

        # output_orig.log_probs / .entropy are already restored per-sample nested
        # tensors (prefix_logprobs did the CP-aware LCE + restore).
        output = {"log_probs": output_orig.log_probs}
        if calculate_entropy:
            output["entropy"] = output_orig.entropy
        return output

    # Safe alternate for hook-less models (e.g. stock HybridModel.forward):
    # normal logits path. Materialize this rank's local logits, gather to full
    # packed order and restore per reader — same machinery as the unfused path.
    _logger.info(
        "prefix_tree dsv41[fused]: model forward does not support the output_processor "
        "hook; using the normal logits path (no LCE)"
    )
    _cp_size, _cp_rank, _cp_group = _cp_info()
    output_orig = model(
        input_ids=ctx.input_ids,
        attention_mask=None,
        position_ids=None,
        packed_seq_params=ctx.packed_seq_params,
        padding_mask=_local_padding_mask(pb, _cp_size, _cp_rank, ctx.input_ids.device),
        labels=None,
    )
    return dsv41_tree_post_processing(
        ctx,
        output_orig,
        functools.partial(_logits_logprob_processor, calculate_entropy=calculate_entropy),
        {"temperature": temperature},
        post_process,
    )
