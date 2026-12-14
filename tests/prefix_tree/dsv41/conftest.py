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

"""Scoped megatron stubs for importing the dsv41 worker glue on CPU hosts.

``verl.utils.prefix_tree.dsv41_forward`` (worker glue) imports
``verl.utils.megatron_utils`` and ``verl.utils.prefix_tree.forward``, both of
which hard-import megatron at module level. On a CPU host without megatron
these handcrafted stubs provide exactly the import-time names that chain
binds, plus a ``parallel_state`` whose ``is_initialized()`` returns False so
the glue takes its documented CP1 default (see ``_cp_info`` in the glue).

The stubs are STRICTLY SCOPED: nothing is installed at conftest import time.
The :func:`dsv41_glue` fixture installs them, imports the real glue, and on
teardown removes every module that was imported under the stubs (the stub
megatron modules AND the verl modules whose import-time binds captured them),
so no unrelated pytest module in the same session ever sees a stub. When a
real megatron is importable no stubs are installed and nothing is removed.

The GPU benchmark never uses these stubs: it runs as a script in an
environment with the real clean-stock megatron on PYTHONPATH.
"""

from __future__ import annotations

import importlib.util
import sys
import types

import pytest

# Verl modules whose import-time binds would capture stub megatron names.
_GLUE_CHAIN_PREFIXES = (
    "megatron",
    "verl.utils.megatron_utils",
    "verl.utils.prefix_tree.dsv41_forward",
    "verl.utils.prefix_tree.forward",
)


def _needs_stub(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is None
    except (ImportError, ValueError):
        return True


def _mod(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__path__ = []
    module.__package__ = name
    sys.modules[name] = module
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _cls(name: str) -> type:
    return type(name, (), {})


def _unavailable(*args, **kwargs):
    raise RuntimeError("megatron stub: real megatron is not importable on this host")


def _install_stubs() -> None:
    parallel_state = _mod("megatron.core.parallel_state")
    parallel_state.is_initialized = lambda: False
    parallel_state.get_global_memory_buffer = _unavailable

    class _PackedSeqParams:
        """Dataclass stand-in: accepts and stores the packed-seq kwargs verbatim."""

        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    packed_seq_params = _mod("megatron.core.packed_seq_params")
    packed_seq_params.PackedSeqParams = _PackedSeqParams
    mappings = _mod("megatron.core.tensor_parallel.mappings")
    mappings.gather_from_sequence_parallel_region = _unavailable
    config_logger = _mod("megatron.core.config_logger")
    config_logger.has_config_logger_enabled = lambda *args, **kwargs: False
    config_logger.log_config_to_disk = lambda *args, **kwargs: None
    tensor_parallel = _mod("megatron.core.tensor_parallel")
    distributed = _mod("megatron.core.distributed")
    distributed.DistributedDataParallel = _cls("DistributedDataParallel")
    distributed.DistributedDataParallelConfig = _cls("DistributedDataParallelConfig")
    enums = _mod("megatron.core.enums")

    class _ModelType:
        encoder_or_decoder = "encoder_or_decoder"
        encoder_and_decoder = "encoder_and_decoder"

    enums.ModelType = _ModelType
    optimizer = _mod("megatron.core.optimizer")
    optimizer.ChainedOptimizer = _cls("ChainedOptimizer")
    transformer = _mod("megatron.core.transformer")
    transformer.MLATransformerConfig = _cls("MLATransformerConfig")
    transformer.TransformerConfig = _cls("TransformerConfig")
    module = _mod("megatron.core.transformer.module")
    module.Float16Module = _cls("Float16Module")
    mtp = _mod("megatron.core.transformer.multi_token_prediction")
    mtp.MTPLossLoggingHelper = _cls("MTPLossLoggingHelper")
    utils = _mod("megatron.core.utils")
    utils.get_attr_wrapped_model = _unavailable
    _mod(
        "megatron.core",
        parallel_state=parallel_state,
        tensor_parallel=tensor_parallel,
        mpu=parallel_state,
        ModelParallelConfig=_cls("ModelParallelConfig"),
    )
    _mod("megatron")


@pytest.fixture
def dsv41_glue():
    """The real worker glue, imported under scoped megatron stubs on CPU hosts."""
    stubbed = _needs_stub("megatron")
    before = set(sys.modules)
    if stubbed:
        _install_stubs()
    try:
        import verl.utils.prefix_tree.dsv41_forward as glue

        yield glue
    finally:
        if stubbed:
            # Remove every module imported under the stubs so no unrelated
            # pytest module in this session ever sees a stub megatron or a
            # verl module whose import-time binds captured one.
            for name in list(set(sys.modules) - before):
                if name.startswith(_GLUE_CHAIN_PREFIXES):
                    del sys.modules[name]
