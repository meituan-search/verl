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
"""Elementwise gradient statistics streamed in FP32 chunks, outside timing.

The parity gate already asserts a zero-violation ``isclose`` elementwise gate;
these accumulators add the previously missing elementwise magnitudes: absolute
and relative max/mean of ``|g_tree - g_packed|`` per parameter (and for the
input gradient separately), plus an optional per-name relative L2 consistent
with the recorded per-module figures.

Semantics (documented, identical for the input gradient):

- relative elementwise value is ``|delta| / max(|packed|, EPSILON)``;
- ``EPSILON = 1e-12``: gradients whose packed magnitude is below the epsilon
  are *not* clipped away — a near-zero packed element with a nonzero delta
  yields a large relative value on purpose, so ``rel_max`` can legitimately
  exceed the typical 1e-2 BF16 noise whenever the packed gradient is almost
  zero. Read ``rel_mean`` together with ``abs_mean``; the gate stays the
  zero-violation ``isclose`` bound, never these statistics.
- cross-rank aggregation over the verification group:
  * sums and counts use SUM for sharded entries (each element lives on
    exactly one EP shard) and MAX for replicated entries (the CP all-reduce
    made them identical on every rank, so MAX counts them exactly once —
    SUM would double count replicated parameters);
  * maxima always use MAX;
- chunked accumulation (1 Mi elements at a time) in FP32 on top of the
  unchanged elementwise tolerance; nothing is materialized or saved beyond
  the per-name scalars.
"""

from __future__ import annotations

import torch

EPSILON = 1e-12
_CHUNK = 1 << 20


class GradStatsAccumulator:
    """Stream elementwise abs/relative max/mean and relative L2 per name."""

    def __init__(self) -> None:
        self._names: list[str] = []
        self._acc: dict[str, list[float]] = {}
        self._replicated: dict[str, bool] = {}
        self._device: torch.device | None = None

    def add(self, name: str, tree: torch.Tensor, packed: torch.Tensor, *, replicated: bool) -> None:
        """Accumulate one parameter's gradients in FP32 chunks."""
        if tree is None and packed is None:
            return
        if tree is None or packed is None:
            raise AssertionError(f"{name}: one arm produced no gradient ({tree is None=}, {packed is None=})")
        if tree.shape != packed.shape:
            raise AssertionError(f"{name}: gradient shape mismatch {tuple(tree.shape)} vs {tuple(packed.shape)}")
        if self._device is None:
            # Reductions below must run on the gradients' device: an NCCL
            # process group cannot all-reduce CPU tensors.
            self._device = tree.device
        elif tree.device != self._device:
            raise AssertionError(f"{name}: gradient device mismatch {tree.device} vs {self._device}")
        acc = self._acc.setdefault(
            name,
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # count, sum_abs, max_abs, sum_rel, max_rel, sq_diff, sq_packed
        )
        if name not in self._names:
            self._names.append(name)
            self._replicated[name] = replicated
        elif self._replicated[name] != replicated:
            raise AssertionError(f"{name}: inconsistent replicated flag")
        flat_t = tree.detach().flatten()
        flat_p = packed.detach().flatten()
        for begin in range(0, flat_t.numel(), _CHUNK):
            block = slice(begin, min(begin + _CHUNK, flat_t.numel()))
            t = flat_t[block].float()
            p = flat_p[block].float()
            delta = (t - p).abs()
            rel = delta / p.abs().clamp_min(EPSILON)
            acc[0] += t.numel()
            acc[1] += float(delta.sum())
            acc[2] = max(acc[2], float(delta.max()) if t.numel() else 0.0)
            acc[3] += float(rel.sum())
            acc[4] = max(acc[4], float(rel.max()) if t.numel() else 0.0)
            diff = t - p
            acc[5] += float(diff.pow(2).sum())
            acc[6] += float(p.pow(2).sum())

    def reduce(self, group=None) -> dict:
        """Aggregate across the verification group and report per-name + global stats."""
        if not self._names:
            return {}
        names = list(self._names)
        device = self._device or torch.device("cpu")
        # On the gradients' device: an NCCL group cannot all-reduce CPU
        # tensors; the report below returns plain Python scalars (CPU).
        sums = torch.tensor(
            [[*self._acc[name][:2], self._acc[name][3]] for name in names],
            dtype=torch.float64,
            device=device,
        )  # count, sum_abs, sum_rel (SUM-or-MAX across ranks)
        maxes = torch.tensor(
            [[self._acc[name][2], self._acc[name][4]] for name in names],
            dtype=torch.float64,
            device=device,
        )
        squares = torch.tensor(
            [[self._acc[name][5], self._acc[name][6]] for name in names],
            dtype=torch.float64,
            device=device,
        )
        replicated = torch.tensor([self._replicated[name] for name in names], dtype=torch.bool, device=device)
        if group is not None and group.size() > 1:
            # Replicated entries are identical on every rank: aggregate sums and
            # counts with MAX (never SUM) so no parameter is counted twice.
            sums_sum = sums.clone()
            squares_sum = squares.clone()
            torch.distributed.all_reduce(sums_sum, op=torch.distributed.ReduceOp.SUM, group=group)
            torch.distributed.all_reduce(squares_sum, op=torch.distributed.ReduceOp.SUM, group=group)
            sums_max = sums.clone()
            torch.distributed.all_reduce(sums_max, op=torch.distributed.ReduceOp.MAX, group=group)
            sums = torch.where(replicated.unsqueeze(1), sums_max, sums_sum)
            # Squares: replicated -> identical, MAX; sharded -> disjoint, SUM.
            squares_max = squares.clone()
            torch.distributed.all_reduce(squares_max, op=torch.distributed.ReduceOp.MAX, group=group)
            squares = torch.where(replicated.unsqueeze(1), squares_max, squares_sum)
            torch.distributed.all_reduce(maxes, op=torch.distributed.ReduceOp.MAX, group=group)

        report = {}
        for i, name in enumerate(names):
            count = int(sums[i, 0])
            report[name] = dict(
                count=count,
                replicated=bool(replicated[i]),
                abs_max=float(maxes[i, 0]),
                abs_mean=float(sums[i, 1] / count) if count else 0.0,
                rel_max=float(maxes[i, 1]),
                rel_mean=float(sums[i, 2] / count) if count else 0.0,
                rel_l2=float(squares[i, 0].sqrt() / max(squares[i, 1].sqrt(), EPSILON)),
            )
        counts = sums[:, 0]
        total = float(counts.sum())
        report["_global"] = dict(
            parameters=len(names),
            count=int(total),
            abs_max=max(entry["abs_max"] for entry in report.values() if isinstance(entry, dict)),
            abs_mean=float(sums[:, 1].sum() / total) if total else 0.0,
            rel_max=max(entry["rel_max"] for entry in report.values() if isinstance(entry, dict)),
            rel_mean=float(sums[:, 2].sum() / total) if total else 0.0,
            semantics=dict(
                relative="|g_tree - g_packed| / max(|g_packed|, eps)",
                epsilon=EPSILON,
                near_zero="rel_* can be large where |g_packed| < eps (near-zero packed elements are not clipped);"
                " the gate remains the zero-violation isclose(atol=2e-4, rtol=4e-2) bound",
                aggregation="sums/counts: SUM for EP-sharded entries, MAX for CP-replicated entries"
                " (identical after the CP all-reduce, so never counted twice); maxima: MAX",
                chunks=f"{_CHUNK} elements, accumulated in FP32",
            ),
        )
        return report
