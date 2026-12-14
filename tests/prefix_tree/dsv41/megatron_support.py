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
"""Locate a clean stock Megatron-LM dsv41 checkout without import shadowing.

The GPU benchmark in this directory needs three things from Megatron-LM that the
verl repository cannot provide: the stock ``megatron`` package itself, the stock
``tests.unit_tests`` process-group helpers (``Utils``) and the stock CSA2 test
builders (``_layer`` / ``_packed``). All DSv4.1 prefix-tree support now lives in
verl (``verl.utils.prefix_tree.dsv41``); the Megatron checkout must be *stock*
dsv41. This module

- resolves the Megatron root from ``MEGATRON_LM_ROOT`` or the default sibling
  ``Megatron-LM-tree-csa2`` next to this verl checkout,
- refuses to run against a checkout that still carries the prototype prefix
  modules (fail closed, see ``PROTOTYPE_MODULES``),
- inserts the Megatron root at ``sys.path[0]`` so the *Megatron* ``tests``
  package wins over verl's own top-level ``tests`` package, and
- refuses (rather than silently rebinding) if a different ``tests`` package is
  already imported, so no import ever shadows ``tests.unit_tests``.

Every helper returns provenance (resolved paths and HEAD shas) so callers can
emit it with their results; see :func:`provenance`.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

# Files that exist only in the prototype branch, never in stock dsv41. Their
# presence means the checkout is not the clean stock base the port targets.
PROTOTYPE_MODULES = (
    "megatron/core/transformer/experimental_attention_variant/csa_utils/verl_prefix.py",
    "megatron/core/transformer/experimental_attention_variant/csa_utils/prefix_attention.py",
    "megatron/core/transformer/experimental_attention_variant/csa_utils/prefix_rotary.py",
)

# Stock Megatron modules this harness relies on, resolved under the Megatron
# root only (never from verl's own ``tests`` package).
STOCK_TEST_MODULES = (
    "tests.unit_tests.test_utilities",
    "tests.unit_tests.transformer.experimental_attention_variant.test_csa2",
    "tests.unit_tests.transformer.experimental_attention_variant.test_dsv41",
)

_VERL_ROOT = Path(__file__).resolve().parents[3]


class MegatronSupportError(RuntimeError):
    """Raised when a usable clean stock Megatron dsv41 checkout is unavailable."""


def _importable_megatron_root() -> Path | None:
    """Root of an already importable stock ``megatron`` package, if any.

    ``megatron`` itself may be a namespace package (``__file__ is None``), so
    resolve through ``megatron.core``: its ``__init__.py`` lives at
    ``<root>/megatron/core/__init__.py``.
    """
    try:
        core = importlib.import_module("megatron.core")
    except ImportError:
        return None
    if getattr(core, "__file__", None):
        return Path(core.__file__).resolve().parents[2]
    try:
        return Path(list(core.__path__)[0]).resolve().parent.parent
    except (OSError, IndexError):
        return None


def resolve_megatron_root() -> Path:
    """Return the clean stock Megatron dsv41 root, verifying it is stock.

    Resolution order: ``MEGATRON_LM_ROOT``, this verl root itself when it
    merges a ``megatron/`` tree (a benchmark stage layout), the default
    sibling checkout next to this verl checkout, then the already importable
    ``megatron`` package origin. A stage needs no env var.
    """
    candidates = []
    raw = os.environ.get("MEGATRON_LM_ROOT")
    if raw:
        candidates.append(Path(raw).expanduser().resolve())
    candidates.append(_VERL_ROOT.resolve())  # merged stage: megatron/ beside verl/
    candidates.append((_VERL_ROOT.parent / "Megatron-LM-tree-csa2").resolve())
    for candidate in candidates:
        if (candidate / "megatron" / "core").is_dir():
            break
    else:
        candidate = _importable_megatron_root()
    if candidate is None or not (candidate / "megatron" / "core").is_dir():
        raise MegatronSupportError(
            "No usable Megatron-LM checkout found: set MEGATRON_LM_ROOT, place "
            "Megatron-LM-tree-csa2 beside this verl checkout (or megatron/ inside "
            "it), or put a stock dsv41 megatron/ on PYTHONPATH."
        )
    root = candidate
    stray = [name for name in PROTOTYPE_MODULES if (root / name).is_file()]
    if stray:
        raise MegatronSupportError(
            "Megatron checkout still contains prototype prefix-tree modules: "
            f"{', '.join(stray)}. The port requires clean stock dsv41; the "
            "prototype snapshot lives in .analysis/verl-dsv41-port/prototype/."
        )
    return root


def _git_head(root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def ensure_import_paths(megatron_root: Path) -> None:
    """Make stock Megatron and its ``tests`` package importable without shadowing.

    The Megatron root is inserted at ``sys.path[0]`` so ``import tests...``
    resolves to Megatron's tests even when the verl root (which also has a
    ``tests`` package) is on the path. If some other ``tests`` package is
    already imported we fail closed instead of rebinding it.
    """
    tests = sys.modules.get("tests")
    if tests is not None:
        location = getattr(tests, "__file__", None) or str(getattr(tests, "__path__", ""))
        try:
            under = bool(tests.__path__) and Path(list(tests.__path__)[0]).resolve().is_relative_to(megatron_root)
        except (OSError, IndexError):
            under = False
        if not under:
            raise MegatronSupportError(
                "Another 'tests' package is already imported "
                f"({location}); importing Megatron's tests.unit_tests would "
                "shadow it. Run the benchmark as a script (torchrun ... "
                "bench_grpo_moe.py) rather than inside a verl pytest process."
            )
    for path in (str(megatron_root), str(_VERL_ROOT)):
        if path not in sys.path:
            sys.path.insert(0, path)
    # The Megatron root must stay at sys.path[0]: it also provides a 'tests'
    # package that has to win over verl's own top-level 'tests' package.
    megatron = str(megatron_root)
    if sys.path[0] != megatron:
        sys.path.remove(megatron)
        sys.path.insert(0, megatron)
    assert sys.path[0] == str(megatron_root)


def import_stock_tests(megatron_root: Path):
    """Import the stock Megatron test helpers under the Megatron root only."""
    ensure_import_paths(megatron_root)
    modules = {}
    for name in STOCK_TEST_MODULES:
        module = importlib.import_module(name)
        file = Path(module.__file__).resolve()
        if not file.is_relative_to(megatron_root):
            raise MegatronSupportError(f"{name} resolved outside the Megatron root: {file} (root {megatron_root})")
        modules[name] = module
    return modules


def provenance(megatron_root: Path) -> dict:
    """Record where every non-verl import in this harness comes from."""
    return {
        "megatron_root": str(megatron_root),
        "megatron_head": _git_head(megatron_root),
        "verl_root": str(_VERL_ROOT),
        "verl_head": _git_head(_VERL_ROOT),
        "prototype_modules_present": [m for m in PROTOTYPE_MODULES if (megatron_root / m).is_file()],
        "stock_test_modules": list(STOCK_TEST_MODULES),
    }
