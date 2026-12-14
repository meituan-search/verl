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

"""CPU regression tests for the streamed elementwise gradient statistics.

Covers the accumulation contract used by the one-case GPU benchmark: absolute
and relative max/mean in FP32 chunks, the documented epsilon behavior near
zero, the relative L2 denominator, and the one-sided/shape fail-closed guards.
Cross-rank aggregation (SUM for sharded, MAX for replicated entries) is
exercised without a process group in :func:`test_reduce_single_process` and by
construction in the benchmark; a distributed unit test would duplicate the
special_distributed category for no additional coverage.
"""

from __future__ import annotations

import pytest
import torch
from grad_stats import EPSILON, GradStatsAccumulator


def test_abs_and_relative_moments_match_reference():
    acc = GradStatsAccumulator()
    gen = torch.Generator().manual_seed(1234)
    packed = torch.randn(5000, generator=gen)
    tree = packed + 0.02 * torch.randn(5000, generator=gen)
    acc.add("w", tree, packed, replicated=True)
    report = acc.reduce()["w"]
    delta = (tree - packed).abs()
    rel = delta / packed.abs().clamp_min(EPSILON)
    assert report["count"] == 5000
    assert report["abs_max"] == pytest.approx(float(delta.max()), rel=1e-5)
    assert report["abs_mean"] == pytest.approx(float(delta.mean()), rel=1e-4)
    assert report["rel_max"] == pytest.approx(float(rel.max()), rel=1e-3)
    assert report["rel_mean"] == pytest.approx(float(rel.mean()), rel=1e-3)
    expected_l2 = (tree - packed).norm() / packed.norm()
    assert report["rel_l2"] == pytest.approx(float(expected_l2), rel=1e-4)


def test_near_zero_packed_elements_are_not_clipped():
    acc = GradStatsAccumulator()
    # |packed| below the epsilon: the relative value must be |delta|/epsilon,
    # i.e. large on purpose, never clipped or skipped.
    acc.add("b", torch.tensor([1e-6]), torch.tensor([1e-13]), replicated=True)
    report = acc.reduce()["b"]
    assert report["abs_max"] == pytest.approx(1e-6, rel=1e-6)
    assert report["rel_max"] == pytest.approx(1e-6 / EPSILON, rel=1e-3)
    assert report["rel_max"] > 1e3  # documented: large values near zero


def test_fp32_chunked_accumulation_matches_dense():
    acc = GradStatsAccumulator()
    gen = torch.Generator().manual_seed(7)
    packed = (torch.randn(3_000_000, generator=gen) / 8).bfloat16()
    tree = (packed.float() + 0.03 * torch.randn(3_000_000, generator=gen)).bfloat16()
    acc.add("big", tree, packed, replicated=True)
    report = acc.reduce()["big"]
    assert report["count"] == 3_000_000
    # FP32 chunk accumulation must not drift from a dense FP32 computation.
    dense_abs = (tree.float() - packed.float()).abs().mean()
    assert report["abs_mean"] == pytest.approx(float(dense_abs), rel=1e-3)


def test_reduce_single_process_reports_global_and_semantics():
    acc = GradStatsAccumulator()
    acc.add("a", torch.ones(4), torch.zeros(4), replicated=True)
    acc.add("b", 2 * torch.ones(2), torch.ones(2), replicated=False)
    report = acc.reduce()
    assert set(k for k in report) == {"a", "b", "_global"}
    assert report["_global"]["parameters"] == 2
    assert report["_global"]["count"] == 6
    assert report["_global"]["abs_max"] == 1.0
    assert report["_global"]["abs_mean"] == pytest.approx((4 * 1.0 + 2 * 1.0) / 6)
    assert report["_global"]["semantics"]["epsilon"] == EPSILON
    assert "SUM for EP-sharded" in report["_global"]["semantics"]["aggregation"]


def test_one_sided_or_mismatched_gradients_fail_closed():
    acc = GradStatsAccumulator()
    with pytest.raises(AssertionError, match="shape mismatch"):
        acc.add("bad", torch.zeros(3), torch.zeros(4), replicated=True)
    with pytest.raises(AssertionError, match="no gradient"):
        acc.add("bad", None, torch.zeros(4), replicated=True)
    with pytest.raises(AssertionError, match="no gradient"):
        acc.add("bad", torch.zeros(4), None, replicated=True)
    # Guards fired before any accumulation: nothing was recorded.
    assert acc.reduce() == {}


def test_missing_gradients_on_both_arms_is_skipped_not_fatal():
    acc = GradStatsAccumulator()
    acc.add("unused", None, None, replicated=True)
    assert acc.reduce() == {}


def test_mixed_devices_fail_closed():
    acc = GradStatsAccumulator()
    acc.add("cpu", torch.zeros(4), torch.zeros(4), replicated=True)
    with pytest.raises(AssertionError, match="device mismatch"):
        acc.add("meta", torch.zeros(4, device="meta"), torch.zeros(4, device="meta"), replicated=True)
    assert set(acc.reduce()) == {"cpu", "_global"}


def test_separate_accumulators_keep_aggregate_counts_independent():
    # Guard for the benchmark's blocking-bug class: the parameter aggregate
    # must never include the input (or forward) rows and vice versa. Each
    # accumulator's _global count reflects ONLY the names added to it.
    params = GradStatsAccumulator()
    io = GradStatsAccumulator()
    params.add("attn.w", torch.zeros(6), torch.ones(6), replicated=True)
    params.add("moe.w", torch.zeros(4), torch.ones(4), replicated=False)
    io.add("input", torch.zeros(10), torch.ones(10), replicated=True)
    io.add("forward_output", torch.zeros(20), torch.ones(20), replicated=True)
    p = params.reduce()
    i = io.reduce()
    assert p["_global"]["count"] == 10  # 6 + 4, NOT 40
    assert i["_global"]["count"] == 30  # 10 + 20, NOT 40
    assert {k for k in p if not k.startswith("_")} == {"attn.w", "moe.w"}
    assert {k for k in i if not k.startswith("_")} == {"input", "forward_output"}
    # Each aggregate's mean is computed over its own rows only.
    assert p["_global"]["abs_mean"] == pytest.approx(1.0)
    assert i["_global"]["abs_mean"] == pytest.approx(1.0)
