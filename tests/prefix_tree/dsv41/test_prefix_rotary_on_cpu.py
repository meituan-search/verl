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
# Adapted from the Megatron-LM-tree-csa2 prototype test
# (tests/unit_tests/.../test_prefix_rotary_cpu.py at commit 8202115171);
# reference helpers (_CPUFrequencyTable, _complex_rotation, config) are
# embedded from the prototype's stock Megatron test module instead of
# importing a Megatron ``tests.unit_tests`` package.

"""CPU regression: explicit, nonmonotone DSv4.1 prefix rotations.

Ported from the prototype's tests/unit_tests/.../test_prefix_rotary_cpu.py
(Megatron-LM-tree-csa2 branch) to the verl-side port: the reference helpers
(frequency table, complex rotation, config, singleton process group) are
embedded here instead of importing Megatron's ``tests.unit_tests`` so this
file never shadows or depends on a Megatron test package.

The unfused path calls stock Megatron's ``apply_rotary_pos_emb``; this test
therefore requires a REAL megatron import (it skips when only the conftest
stub is installed, e.g. plain CPU CI) and runs on CPU wherever megatron is
installed, exactly as the prototype test did.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from verl.utils.prefix_tree.dsv41.prefix_rotary import apply_prefix_rope


def _real_megatron_or_skip():
    """Return megatron's embeddings module, skipping on stub-only hosts."""
    try:
        import megatron.core.models.common.embeddings as emb

        if str(getattr(emb, "__file__", "")).startswith("<stub"):
            raise ImportError
        return emb
    except ImportError:
        pytest.skip("prefix rotary reference path needs a real megatron install")


class _CPUFrequencyTable(nn.Module):
    """Deterministic frequency inputs; the production RoPE operation is unchanged."""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("frequencies", 160000 ** (-torch.arange(0, dim, 2).float() / dim))

    def forward(self, length, packed_seq=False):
        angles = torch.outer(torch.arange(length, device=self.frequencies.device).float(), self.frequencies)
        return torch.cat((angles, angles), dim=-1)[:, None, None, :]


def _complex_rotation(x, dim, positions, valid, frequency_table):
    """Independent complex-number multiplication, padding removed before arithmetic."""
    safe_x = x.masked_fill(~valid.reshape(-1, *([1] * (x.ndim - 1))), 0)
    pairs = safe_x[..., -dim:].float().reshape(*safe_x.shape[:-1], dim // 2, 2)
    values = torch.view_as_complex(pairs.contiguous())
    angles = torch.outer(positions.float(), frequency_table.frequencies)
    phase = torch.polar(torch.ones_like(angles), angles)
    phase = phase.reshape(x.shape[0], *([1] * (x.ndim - 2)), dim // 2)
    rotated = torch.view_as_real(values * phase).flatten(-2).to(x.dtype)
    return torch.cat((safe_x[..., :-dim], rotated), dim=-1)


def _config(dtype):
    return SimpleNamespace(
        apply_rope_fusion=False,
        dsv4_version="v4.1",
        qk_pos_emb_head_dim=4,
        params_dtype=dtype,
        bf16=dtype == torch.bfloat16,
        # Stock DSv4.1 forbids rotary_interleaved=True on the config (stock
        # test_dsv41.py rejects it); the runtime passes the interleaved MLA
        # rotation explicitly as mla_rotary_interleaved=True instead. A True
        # config field would take stock _rotate_half's 4-D interleaved branch
        # and IndexError on this test's 3-D rows.
        rotary_interleaved=False,
        multi_latent_attention=True,
        mrope_section=None,
    )


def _groups():
    """A real singleton ProcessGroup supplies size/rank without starting collectives."""

    class _PG:
        def size(self):
            return 1

        def rank(self):
            return 0

    return SimpleNamespace(cp=_PG())


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("heads", [1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_explicit_rows_match_complex_rotation(inverse, heads, dtype):
    _real_megatron_or_skip()
    config = _config(dtype)
    table = _CPUFrequencyTable(4)
    ids = torch.tensor([0, 2, 4, 6, 4, 6, 0, 2])
    raw = torch.randn(len(ids), heads, 8, dtype=dtype, generator=torch.Generator().manual_seed(42))
    x, ref = raw.clone().requires_grad_(), raw.clone().requires_grad_()
    actual = apply_prefix_rope(x, table, config, ids, max_seqlen=8, cp_group=_groups().cp, inverse=inverse)
    expected = _complex_rotation(ref, 4, -ids if inverse else ids, ids >= 0, table)
    tolerance = 2e-6 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    # Shared input storage is never rewritten and the content half is untouched.
    assert torch.equal(raw, x) and torch.equal(actual[..., :4], raw[..., :4])
    probe = raw.flip(0)
    actual.backward(probe.clone())
    expected.backward(probe)
    torch.testing.assert_close(x.grad, ref.grad, atol=tolerance, rtol=tolerance)


def test_guards_fail_closed():
    table = _CPUFrequencyTable(4)
    config = _config(torch.float32)
    x = torch.randn(4, 2, 8)
    ids = torch.tensor([0, 1, 2, 3])
    for bad_version in ("v4", None):
        fields = vars(_config(torch.float32))
        fields["dsv4_version"] = bad_version
        wrong = SimpleNamespace(**fields)
        with pytest.raises(ValueError, match="DSv4.1"):
            apply_prefix_rope(x, table, wrong, ids, max_seqlen=8, cp_group=_groups().cp)
    with pytest.raises(ValueError, match="one position ID"):
        apply_prefix_rope(x, table, config, ids[:2], max_seqlen=8, cp_group=_groups().cp)
    with pytest.raises(TypeError, match="int32 or int64"):
        apply_prefix_rope(x, table, config, ids.float(), max_seqlen=8, cp_group=_groups().cp)
    with pytest.raises(ValueError, match="positive table bound"):
        apply_prefix_rope(x, table, config, ids, max_seqlen=0, cp_group=_groups().cp)
    # Out-of-table positions trip the async assert guard even on CPU.
    with pytest.raises((RuntimeError, AssertionError)):
        apply_prefix_rope(x, table, config, ids * 8, max_seqlen=8, cp_group=_groups().cp)
    # Empty rows pass straight through.
    empty = torch.zeros(0, 2, 8)
    out = apply_prefix_rope(empty, table, config, torch.zeros(0, dtype=torch.long), max_seqlen=8, cp_group=_groups().cp)
    assert out.shape == empty.shape
