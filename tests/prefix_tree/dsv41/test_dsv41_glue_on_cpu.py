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

"""Focused CPU tests for the dsv41 worker glue's unfused post-processing.

Covers, through the ACTUAL glue entry points (``prepare_dsv41`` +
``dsv41_tree_post_processing``, the same callables ``model_forward``
dispatches to):

- per-reader rolled next-token labels: ``prepare_dsv41`` sets
  ``pb.per_sample_labels`` exactly once from the rolled input tokens, in
  ORIGINAL sample order;
- permuted ``leaf_to_sample``: a subtrie whose leaves map to samples in a
  permuted order still restores each sample's own tokens and labels;
- the restore + per-sample logits contract: token-coded logits flow through
  the adapter restore to each reader's own rows and the captured per-sample
  labels equal each sample's rolled tokens;
- tensor-device access: the prefix metadata is prepared from the input
  tensors' device (CPU here — no hard-coded device anywhere in the glue);
- prepopulated position IDs are threaded through the packed batch;
- fail-closed guards: vision/MTP refusal, missing subtrie, and non-DSv4.1
  model refusal; plus the ``post_process=False`` and ``ctx=None``
  passthroughs.

Requires the conftest megatron stubs; the CPU-only dsv41 package imports
lazily (torch+numpy at import).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from verl.utils.prefix_tree.tree import PrefixSubTrie, PrefixTrie

# The glue itself is imported through the scoped ``dsv41_glue`` fixture so its
# import-time megatron stubs never leak to unrelated pytest modules.


def _roll(sample: list[int]) -> torch.Tensor:
    """Rolled next-token labels, one per reader row, terminal padded with 0."""
    t = torch.tensor(sample)
    return torch.cat([t[1:], torch.zeros(1, dtype=t.dtype)])


def _stub_model(csa_window_size: int = 4, variant: str = "dsv4_hybrid"):
    return SimpleNamespace(
        config=SimpleNamespace(
            experimental_attention_variant=variant,
            csa_window_size=csa_window_size,
            max_position_embeddings=None,
        )
    )


def _samples():
    prefix = [1, 2, 3, 4, 5]
    a = prefix + [6, 7, 8, 9]
    b = prefix + [10, 11, 12]
    return [a, b + [13, 14, 15, 16], b, prefix, a, [20, 21, 22]]


def _subtrie(samples, permute: bool = False):
    """Build the per-microbatch subtrie; ``permute`` permutes the LEAF order.

    Permuting leaf order (leaf_ids and leaf_to_sample together, keeping each
    leaf mapped to its owning sample) exercises order-independent restoration:
    packing follows the leaf order, per-sample labels stay in sample order.
    """
    trie = PrefixTrie()
    for i, s in enumerate(samples):
        trie.insert(torch.tensor(s).numpy(), i)
    trie.finalize()
    ends = [max(n.node_idx for n in trie if i in n.sequence_ids) for i in range(len(samples))]
    order = list(range(len(samples)))
    if permute and len(order) > 1:
        # Deterministic non-identity rotation of the leaf order.
        shift = len(order) // 2
        order = order[shift:] + order[:shift]
    return PrefixSubTrie(trie, [ends[p] for p in order], list(order), len(samples))


def _args(subtrie, position_ids=None):
    return {
        "prefix_tree_subtree": subtrie,
        "position_ids": position_ids,
        "loss_mask": None,
        "temperature": None,
        "use_prefix_tree": True,
    }


def _nested(samples):
    return torch.nested.nested_tensor([torch.tensor(s) for s in samples], layout=torch.jagged)


def _token_coded_logits(ctx, vocab):
    """Tree-row i carries one-hot(reader label at row i) — the real labels.

    ``tree_packed_labels`` holds boundary sentinels where strict-prefix
    readers disagree; the REAL per-reader labels ride ``per_sample_labels``.
    Mapping them to tree rows through the stock restore (packed row -> tree
    row) makes every reader's restored rows decode its OWN rolled labels and
    the processor's label gather hit the one-hot peak (logprob exactly 0).
    """
    from verl.utils.prefix_tree.magi import restore_flat_to_nested

    pb = ctx.pb
    real = pb.real_tokens
    addr = restore_flat_to_nested(torch.arange(real), pb).values()  # packed row -> tree row
    flat_labels = torch.cat(pb.per_sample_labels)  # per-sample concatenation order
    assert addr.numel() == flat_labels.numel() == real
    tree_labels = torch.zeros(real, dtype=flat_labels.dtype)
    tree_labels[addr.long()] = flat_labels
    logits = torch.zeros(pb.tree_packed_input_ids.numel(), vocab)
    logits[torch.arange(real), tree_labels.long()] = 8.0
    return logits


def test_prepare_rolls_labels_per_reader_in_original_order(dsv41_glue):
    samples = _samples()
    ctx = dsv41_glue.prepare_dsv41(_stub_model(), _nested(samples), _args(_subtrie(samples, permute=True)), {})
    assert ctx.attention == dsv41_glue.DSV41_ATTENTION == "dsv41"
    # Per-reader rolled next-token labels in ORIGINAL sample order, exactly
    # once, despite the permuted leaf_to_sample in the subtrie.
    assert len(ctx.pb.per_sample_labels) == len(samples)
    for label, sample in zip(ctx.pb.per_sample_labels, samples, strict=True):
        assert torch.equal(label, _roll(sample))
    # CP1 default: local slice is the whole padded batch, on the input device.
    assert ctx.input_ids.shape[0] == 1
    assert ctx.input_ids.numel() == ctx.pb.tree_packed_input_ids.numel()
    assert ctx.input_ids.device.type == "cpu"
    assert ctx.position_ids.device.type == "cpu"
    # Prefix metadata reaches the model boundary through the marked stock kwarg.
    assert ctx.packed_seq_params is not None
    assert getattr(ctx.packed_seq_params, "_csa2_prefix", None) is not None


def _run_post_processing_case(glue, samples, permute):
    """Drive the real glue end to end; return (captured, result, ctx, vocab)."""
    captured = []

    def logits_processor(sample_logits, *, label, temperature, **_):
        captured.append((sample_logits.detach().clone(), label.detach().clone(), temperature))
        # Same squeeze+gather contract as the glue's reference processor.
        logits = sample_logits.squeeze(1).float()
        return {"logprob": torch.log_softmax(logits, dim=-1).gather(-1, label.long())}

    ctx = glue.prepare_dsv41(_stub_model(), _nested(samples), _args(_subtrie(samples, permute=permute)), {})
    vocab = int(ctx.pb.tree_packed_input_ids.max()) + 1
    tree_labels = ctx.pb.tree_packed_labels
    logits = torch.zeros(ctx.pb.tree_packed_input_ids.numel(), vocab)
    logits[torch.arange(ctx.pb.real_tokens), tree_labels[: ctx.pb.real_tokens].long()] = 8.0
    result = glue.dsv41_tree_post_processing(ctx, logits.unsqueeze(0), logits_processor, _args(None), post_process=True)
    return captured, result, ctx, vocab


def test_post_processing_exact_when_no_reader_divergence(dsv41_glue):
    # Identical readers share every node with agreeing continuations, so no
    # boundary sentinel exists: every restored row must decode to the shared
    # rolled labels and every label logprob is exactly 0.
    a = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    samples = [a, a, [20, 21, 22], a, [20, 21, 22]]
    captured, result, ctx, vocab = _run_post_processing_case(dsv41_glue, samples, permute=True)
    # One-hot peak logprob: 8.0 in a vocab-sized row, identical on every hit row.
    hit = 8.0 - math.log(math.exp(8.0) + vocab - 1)
    assert len(captured) == len(samples)
    for i, (logits, label, temperature) in enumerate(captured):
        assert torch.equal(label.reshape(-1), _roll(samples[i]))
        assert torch.equal(logits.squeeze(1).argmax(-1), _roll(samples[i]))
        assert temperature is not None and torch.all(temperature == 1.0)
    logprobs = result["logprob"]
    assert logprobs.is_nested and logprobs.size(0) == len(samples)
    for i in range(len(samples)):
        assert torch.allclose(logprobs[i], torch.full_like(logprobs[i], hit))


def test_post_processing_per_reader_labels_and_consistent_restore(dsv41_glue):
    # With strict prefixes, boundary rows (where readers disagree on the next
    # token) carry the shared sentinel in the packed labels; every other row
    # must still decode to each reader's OWN rolled label.
    samples = _samples()
    captured, result, ctx, vocab = _run_post_processing_case(dsv41_glue, samples, permute=True)
    hit = 8.0 - math.log(math.exp(8.0) + vocab - 1)
    assert len(captured) == len(samples)
    for i, (logits, label, temperature) in enumerate(captured):
        # Each reader is scored against its OWN rolled next-token labels.
        assert torch.equal(label.reshape(-1), _roll(samples[i]))
        assert temperature is not None and torch.all(temperature == 1.0)
        decoded = logits.squeeze(1).argmax(-1)
        rolled = _roll(samples[i])
        sentinel_rows = decoded != rolled
        # Non-boundary rows decode exactly to the reader's own labels;
        # boundary rows decode to the shared sentinel 0.
        assert torch.equal(decoded[~sentinel_rows], rolled[~sentinel_rows])
        assert torch.all(decoded[sentinel_rows] == 0)
    logprobs = result["logprob"]
    assert logprobs.is_nested and logprobs.size(0) == len(samples)
    for i in range(len(samples)):
        # Logprob is exactly 0 wherever the decoded row matches the label,
        # and the one-hot miss constant wherever it does not.
        decoded = captured[i][0].squeeze(1).argmax(-1)
        zeros = decoded == captured[i][1].reshape(-1)
        assert torch.allclose(logprobs[i][zeros], torch.full_like(logprobs[i][zeros], hit))
        assert torch.all(logprobs[i][~zeros] < -7.0)


def test_prepopulated_position_ids_thread_through_packed_batch(dsv41_glue):
    samples = _samples()
    positions = [torch.arange(len(s)) + 7 for s in samples]
    args = _args(
        _subtrie(samples, permute=False),
        position_ids=torch.nested.nested_tensor(positions, layout=torch.jagged),
    )
    ctx = dsv41_glue.prepare_dsv41(_stub_model(), _nested(samples), args, {})
    # Tree packing is BFS-ordered, not per-sample: restore per reader and
    # compare against the original per-sample positions.
    from verl.utils.prefix_tree.magi import restore_flat_to_nested

    packed = ctx.pb.tree_packed_position_ids[: ctx.pb.real_tokens]
    restored = restore_flat_to_nested(packed, ctx.pb).values()
    assert torch.equal(restored, torch.cat([p for p in positions]))
    assert ctx.position_ids.device.type == "cpu"


def test_prepare_merges_local_padding_mask_into_model_kwargs(dsv41_glue):
    samples = _samples()
    model_kwargs: dict = {}
    ctx = dsv41_glue.prepare_dsv41(
        _stub_model(), _nested(samples), _args(_subtrie(samples, permute=True)), model_kwargs
    )
    # Local bool [1, T_local] mask, True exactly on the alignment-padded rows
    # (CP1: the whole padded batch; real rows first, storage padding after).
    mask = model_kwargs["padding_mask"]
    t_local = ctx.pb.tree_packed_input_ids.numel()
    assert mask.shape == (1, t_local) and mask.dtype == torch.bool
    assert torch.equal(mask[0], torch.arange(t_local) >= ctx.pb.real_tokens)
    # A pre-existing padding_mask is refused, never silently overwritten.
    with pytest.raises(RuntimeError, match="padding_mask"):
        dsv41_glue.prepare_dsv41(
            _stub_model(),
            _nested(samples),
            _args(_subtrie(samples)),
            {"padding_mask": torch.zeros(1, 4, dtype=torch.bool)},
        )


def test_glue_fail_closed_guards(dsv41_glue):
    samples = _samples()
    nested = _nested(samples)
    subtrie = _subtrie(samples, permute=False)
    with pytest.raises(RuntimeError, match="vision"):
        dsv41_glue.prepare_dsv41(_stub_model(), nested, _args(subtrie), {}, vision_model=True)
    with pytest.raises(RuntimeError, match="MTP"):
        dsv41_glue.prepare_dsv41(_stub_model(), nested, _args(subtrie), {}, mtp_enable_train=True)
    with pytest.raises(RuntimeError, match="prefix_tree_subtree"):
        dsv41_glue.prepare_dsv41(_stub_model(), nested, {"position_ids": None}, {})
    with pytest.raises(RuntimeError, match="dsv4_hybrid"):
        dsv41_glue.prepare_dsv41(_stub_model(variant="other"), nested, _args(subtrie), {})


def test_passthrough_without_post_process_or_ctx(dsv41_glue):
    samples = _samples()
    ctx = dsv41_glue.prepare_dsv41(_stub_model(), _nested(samples), _args(_subtrie(samples)), {})
    output = torch.randn(3, 5, 7)
    # Without post-processing the glue only normalizes the layout (3-D with a
    # non-unit leading dim is transposed to (T, B, V)); ctx=None is untouched.
    assert torch.equal(
        dsv41_glue.dsv41_tree_post_processing(ctx, output, None, None, post_process=False),
        output.permute(1, 0, 2),
    )
    flat = torch.randn(5, 7)
    assert torch.equal(dsv41_glue.dsv41_tree_post_processing(ctx, flat, None, None, post_process=False), flat)
    assert torch.equal(dsv41_glue.dsv41_tree_post_processing(None, output, None, None, post_process=True), output)
