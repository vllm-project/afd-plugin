# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""One table owns upstream signature checks for scoped runtime patches."""

import ast
import importlib
import inspect
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import get_type_hints

import pytest

PATCHES = "afd_plugin.compat.patches"
ENGINE_CORE = "vllm.v1.engine.core"
GPU_RUNNER = "vllm.v1.worker.gpu.model_runner"
GPU_DP = "vllm.v1.worker.gpu.dp_utils"
GPU_UBATCH = "vllm.v1.worker.gpu.ubatch_utils"


def _resolved_signature(function, namespace):
    signature = inspect.signature(function)
    hints = get_type_hints(function, globalns=namespace, localns=namespace)
    return signature.replace(
        parameters=[
            parameter.replace(annotation=hints.get(name, parameter.annotation))
            for name, parameter in signature.parameters.items()
        ],
        return_annotation=hints.get("return", signature.return_annotation),
    )


def _upstream_signature(module, owner, symbol, extra_namespace):
    # Read the installed upstream definition because general-plugin import may
    # already have replaced its live binding. Never compare a patch to itself.
    tree = ast.parse(Path(module.__file__).read_text())
    nodes = tree.body
    if owner:
        nodes = next(
            node
            for node in nodes
            if isinstance(node, ast.ClassDef) and node.name == owner
        ).body
    function = next(
        node
        for node in nodes
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == symbol
    )
    function.body = [ast.Pass()]
    function.decorator_list = []
    definition = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            function,
        ],
        type_ignores=[],
    )
    namespace = vars(module) | extra_namespace
    exec(
        compile(ast.fix_missing_locations(definition), module.__file__, "exec"),
        namespace,
    )
    return _resolved_signature(namespace[symbol], namespace)


@contextmanager
def _use_installed_patch(binding, symbol, marker_name, install):
    """Exercise an installer while restoring its exact prior descriptor/marker."""
    original = inspect.getattr_static(binding, symbol)
    had_marker = marker_name in vars(binding)
    previous_marker = vars(binding).get(marker_name)
    if had_marker:
        delattr(binding, marker_name)
    try:
        assert install()
        yield
    finally:
        setattr(binding, symbol, original)
        if had_marker:
            setattr(binding, marker_name, previous_marker)
        elif marker_name in vars(binding):
            delattr(binding, marker_name)


@pytest.mark.parametrize(
    "target_module, owner, symbol, adapter_module, scope_name",
    [
        pytest.param(
            ENGINE_CORE, "EngineCore", "__init__", "engine_core", None, id="engine-init"
        ),
        pytest.param(
            ENGINE_CORE,
            "EngineCore",
            "_initialize_kv_caches",
            "engine_core",
            None,
            id="engine-kv",
        ),
        pytest.param(
            ENGINE_CORE,
            "EngineCore",
            "shutdown",
            "engine_core",
            None,
            id="engine-shutdown",
        ),
        pytest.param(
            ENGINE_CORE,
            "EngineCoreProc",
            "run_busy_loop",
            "engine_core",
            None,
            id="engine-loop",
        ),
        pytest.param(
            ENGINE_CORE,
            "DPEngineCoreProc",
            "run_busy_loop",
            "engine_core",
            None,
            id="dp-engine-loop",
        ),
        pytest.param(
            ENGINE_CORE,
            "EngineCoreProc",
            "run_engine_core",
            "async_dp_engine",
            None,
            id="engine-process",
        ),
        pytest.param(
            "vllm.v1.engine.utils",
            None,
            "launch_core_engines",
            "async_dp_engine",
            None,
            id="engine-launch",
        ),
        pytest.param(
            "vllm.forward_context",
            None,
            "set_forward_context",
            "async_dp_forward_context",
            None,
            id="forward-context",
        ),
        pytest.param(
            "vllm.engine.arg_utils",
            "EngineArgs",
            "create_engine_config",
            "config_validation",
            None,
            id="engine-config",
        ),
        pytest.param(
            "vllm.config.vllm",
            "VllmConfig",
            "__post_init__",
            "config_validation",
            None,
            id="config-revalidation",
        ),
        pytest.param(
            GPU_UBATCH,
            None,
            "maybe_build_ubatch_runner",
            "gpu_mrv2_ubatching",
            None,
            id="dbo-factory",
        ),
        pytest.param(
            GPU_UBATCH,
            "UBatchRunner",
            "_make_forward_contexts",
            "gpu_mrv2_ubatching",
            None,
            id="dbo-contexts",
        ),
        pytest.param(
            GPU_DP,
            None,
            "dispatch_cg_and_sync_dp",
            "gpu_mrv2_ubatching",
            None,
            id="dbo-dispatch",
        ),
        pytest.param(
            "vllm.v1.worker.gpu.spec_decode.gemma4.speculator",
            "Gemma4Speculator",
            "_create_draft_vllm_config",
            "gpu_gemma4_mtp",
            None,
            id="gemma4-assistant-config",
        ),
        pytest.param(
            GPU_DP,
            None,
            "sync_cudagraph_and_dp_padding",
            "gpu_mrv2_ubatching",
            None,
            id="dbo-padding-sync",
        ),
        pytest.param(
            "vllm.v1.worker.gpu.cudagraph_utils",
            None,
            "prepare_inputs_to_capture",
            None,
            "capture-inputs",
            id="capture-inputs",
        ),
        pytest.param(
            GPU_RUNNER,
            None,
            "dispatch_cg_and_sync_dp",
            None,
            "camp2p-dispatch",
            id="camp2p-dispatch",
        ),
        pytest.param(
            "vllm.v1.worker.workspace",
            "WorkspaceManager",
            "_get_workspace_id",
            None,
            "v4-workspace-slot",
            id="v4-workspace-slot",
        ),
        pytest.param(
            "vllm.v1.worker.gpu.spec_decode.dspark.speculator",
            "DSparkSpeculator",
            "load_draft_model",
            None,
            "v41-dspark-drafter",
            id="v41-dspark-drafter",
        ),
        pytest.param(
            GPU_UBATCH,
            "UBatchRunner",
            "prepare",
            None,
            "ubatch-prepare",
            id="ubatch-prepare",
        ),
        pytest.param(
            GPU_UBATCH,
            "UBatchRunner",
            "prepare",
            None,
            "dsa-indexer-sm-budget",
            id="dsa-indexer-sm-budget",
        ),
        pytest.param(
            "vllm.v1.worker.gpu.cudagraph_utils",
            "ModelCudaGraphManager",
            "run_fullgraph",
            None,
            "fullgraph-replay",
            id="fullgraph-replay",
        ),
        pytest.param(
            "vllm.v1.worker.gpu.spec_decode.dflash.cudagraph",
            None,
            "_prepare_dflash_inputs_to_capture",
            None,
            "npu-draft-capture",
            id="npu-draft-capture",
        ),
        pytest.param(
            "vllm_ascend.worker.v2.spec_decode.dflash.aclgraph",
            "DFlashAclGraphManager",
            "run_fullgraph",
            None,
            "npu-draft-replay",
            id="npu-draft-replay",
        ),
        pytest.param(
            "vllm_ascend.ascend_config",
            None,
            "init_ascend_config",
            "npu.ascend_config",
            None,
            id="npu-config-factory",
        ),
        pytest.param(
            "vllm_ascend.patch.platform.patch_engine_core",
            None,
            "_run_engine_core_patch_func",
            "npu.ascend_config:run_afd_ascend_engine_core",
            None,
            id="npu-child-engine",
        ),
        pytest.param(
            GPU_RUNNER,
            None,
            "maybe_build_ubatch_runner",
            None,
            "npu-dbo-factory",
            id="npu-dbo-factory",
        ),
        pytest.param(
            GPU_RUNNER,
            None,
            "dispatch_cg_and_sync_dp",
            None,
            "npu-dbo-dispatch",
            id="npu-dbo-dispatch",
        ),
        pytest.param(
            GPU_UBATCH,
            None,
            "_slice_input_batch",
            None,
            "npu-dbo-slicing",
            id="npu-dbo-slicing",
        ),
        pytest.param(
            "vllm.v1.worker.gpu.cudagraph_utils",
            "ModelCudaGraphManager",
            "run_fullgraph",
            None,
            "npu-fullgraph-replay",
            id="npu-fullgraph-replay",
        ),
        pytest.param(
            "vllm_ascend.platform",
            "NPUPlatform",
            "check_and_update_config",
            None,
            "npu-platform-config",
            id="npu-platform-config",
        ),
        pytest.param(
            "vllm_ascend.compilation.updatable_graph",
            "UpdatableGraph",
            "register_task",
            None,
            "npu-ubatch-register-task",
            id="npu-ubatch-register-task",
        ),
        pytest.param(
            "vllm_ascend.worker.v2.aclgraph_utils",
            "ModelAclGraphManager",
            "_updatable_graph_replay",
            None,
            "npu-ubatch-updatable-replay",
            id="npu-ubatch-updatable-replay",
        ),
    ],
)
def test_patch_preserves_upstream_signature(
    target_module, owner, symbol, adapter_module, scope_name
):  # long-test: scoped table bindings.
    pytest.importorskip("torch")
    pytest.importorskip("vllm")
    from vllm.platforms import current_platform

    on_ascend = current_platform.device_type == "npu"
    if (
        adapter_module in {"async_dp_engine", "async_dp_forward_context"}
        and not on_ascend
    ):
        pytest.skip("Async DP overrides apply only to the pinned Ascend runtime")
    if on_ascend and (
        adapter_module in {"gpu_mrv2_ubatching", "gpu_gemma4_mtp"}
        or scope_name
        in {
            "fullgraph-replay",
            "v4-workspace-slot",
            "dsa-indexer-sm-budget",
            "v41-dspark-drafter",
        }
    ):
        pytest.skip("CUDA overrides apply only to the pinned GPU runtime")
    # Ascend's platform module replaces TYPE_CHECKING-only config names with
    # None at runtime. Resolve the source annotation against its real class.
    from vllm.config import VllmConfig  # noqa: F401

    # 0.34 annotates UBatchRunner.prepare lazily; resolving that string needs
    # the names in this frame's namespace.
    from vllm.v1.worker.gpu.cudagraph_utils import (  # noqa: F401
        BatchExecutionDescriptor,
    )
    from vllm.v1.worker.gpu.dp_utils import DPSyncState  # noqa: F401

    if (
        target_module.startswith("vllm_ascend.")
        or adapter_module is not None
        and adapter_module.startswith("npu.")
        or scope_name is not None
        and scope_name.startswith("npu-")
        or scope_name == "camp2p-dispatch"
    ):
        if not on_ascend:
            pytest.skip("Ascend overrides apply only to the pinned Ascend runtime")
        pytest.importorskip("torch_npu")
        pytest.importorskip("vllm_ascend")
    if scope_name == "capture-inputs":
        from vllm.v1.worker.gpu.pcp_manager import PCPManager  # noqa: F401
    target = importlib.import_module(target_module)
    # These call sites import the native definition by value. Its defining
    # module owns the AST, even if the call-site alias has already been patched.
    if scope_name in {"camp2p-dispatch", "npu-dbo-dispatch"}:
        expected_module = importlib.import_module(GPU_DP)
    elif scope_name == "npu-dbo-factory":
        expected_module = importlib.import_module(GPU_UBATCH)
    else:
        expected_module = target
    expected = _upstream_signature(expected_module, owner, symbol, locals())
    binding: object = target
    patch_symbol = symbol
    auxiliary_bindings = []
    if scope_name == "capture-inputs":
        from afd_plugin.v1.worker import attention_model_runner_v2 as adapter

        tracker = adapter._AFDCaptureEventTracker([])
        runner = SimpleNamespace(
            device=SimpleNamespace(type="npu" if on_ascend else "cuda"),
        )
        scope = adapter._use_afd_capture_input_preparation(runner, tracker)
    elif scope_name in {"npu-draft-capture", "npu-draft-replay"}:
        from vllm.config import CUDAGraphMode

        from afd_plugin.v1.worker.npu import dspark_speculator as adapter

        if scope_name == "npu-draft-capture":
            runner = SimpleNamespace(
                speculative_config=SimpleNamespace(enforce_eager=True),
                _afd_is_graph_capturing=False,
                _afd_is_graph_replaying=False,
            )
            manager = SimpleNamespace(
                _capture_descs={CUDAGraphMode.FULL: []},
                _max_full_descs_to_capture=None,
            )
            scope = adapter._use_afd_draft_capture(runner, manager)
        else:
            native_class = getattr(target, owner)
            binding = native_class.__new__(native_class)
            scope = adapter._use_afd_draft_replay(SimpleNamespace(), binding, 1)
    elif scope_name == "camp2p-dispatch":
        from afd_plugin.v1.worker.npu import attention_model_runner_v2 as adapter

        scope = adapter._use_camp2p_dp_padding(4, 2)
    elif scope_name == "v4-workspace-slot":
        from afd_plugin.compat.patches import gpu_deepseek_v4_dbo as adapter

        native_class = getattr(target, owner)
        binding = native_class.__new__(native_class)
        scope = adapter._use_flashmla_workspace_slot(binding, 0)
    elif scope_name == "v41-dspark-drafter":
        from afd_plugin.compat.patches import gpu_deepseek_v41_dspark as adapter

        native_class = getattr(target, owner)
        binding = native_class.__new__(native_class)
        scope = adapter.use_v41_dspark_drafter(binding)
    elif scope_name == "dsa-indexer-sm-budget":
        # GLM-5.x DBO binds this inside the AFD preparation wrapper, which the
        # ubatch-prepare case checks; check the inner replacement directly.
        from afd_plugin.compat.patches import gpu_deepseek_v32_dbo as adapter

        native_class = getattr(target, owner)
        binding = native_class.__new__(native_class)
        scope = adapter.use_dsa_indexer_sm_budget(binding)
    elif scope_name in {"ubatch-prepare", "fullgraph-replay", "npu-fullgraph-replay"}:
        if scope_name == "npu-fullgraph-replay":
            from afd_plugin.v1.worker.npu import attention_model_runner_v2 as adapter
        else:
            from afd_plugin.v1.worker import attention_model_runner_v2 as adapter

        native_class = getattr(target, owner)
        binding = native_class.__new__(native_class)
        if scope_name == "ubatch-prepare":
            model = SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v2"))
            scope = adapter._use_afd_ubatch_preparation(
                SimpleNamespace(
                    ubatch_runner=binding,
                    vllm_config=SimpleNamespace(model_config=model),
                    device=SimpleNamespace(type="npu" if on_ascend else "cuda"),
                )
            )
        else:
            scope = adapter._use_afd_fullgraph_replay_hook(
                SimpleNamespace(cudagraph_manager=binding), 1
            )
    elif scope_name in {
        "npu-dbo-factory",
        "npu-dbo-dispatch",
        "npu-dbo-slicing",
    }:
        from afd_plugin.compat.patches.npu import mrv2_ubatching as adapter

        if scope_name == "npu-dbo-factory":
            scope = adapter.use_npu_ubatch_factory(SimpleNamespace())
            ubatch_module = importlib.import_module(GPU_UBATCH)
            auxiliary_bindings.append(
                (
                    ubatch_module,
                    "create_sm_control_context",
                    ubatch_module.create_sm_control_context,
                )
            )
        elif scope_name == "npu-dbo-dispatch":
            scope = adapter.use_async_cam_dbo_dispatch()
        else:
            scope = adapter.use_npu_input_batch_slicing()
    elif scope_name == "npu-platform-config":
        from afd_plugin.compat.patches.npu import ascend_platform as adapter

        binding = target.NPUPlatform
        scope = _use_installed_patch(
            binding,
            symbol,
            adapter._ASCEND_PLATFORM_PATCH_ATTR,
            adapter.apply_afd_ascend_dbo_config_patch,
        )
    elif scope_name in {"npu-ubatch-register-task", "npu-ubatch-updatable-replay"}:
        from afd_plugin.v1.worker.npu import mla_graph as adapter

        binding = SimpleNamespace(**{symbol: getattr(getattr(target, owner), symbol)})
        if scope_name == "npu-ubatch-register-task":
            scope = adapter.use_ubatch_graph_registration(binding)
        else:
            scope = adapter.use_ubatch_replay_metadata(binding, ())
    else:
        adapter_name, _, renamed_symbol = adapter_module.partition(":")
        adapter = importlib.import_module(f"{PATCHES}.{adapter_name}")
        binding = getattr(target, owner) if adapter_name == "engine_core" else adapter
        patch_symbol = renamed_symbol or symbol
        scope = nullcontext()
    original = getattr(binding, symbol) if scope_name else None
    with scope:
        patched = getattr(binding, patch_symbol)
        callable_patch = patched.__func__ if inspect.ismethod(patched) else patched
        namespace = vars(target) | vars(adapter) | locals()
        if target_module == ENGINE_CORE and symbol == "run_busy_loop":
            native_wrapper = target.fault_tolerant_wrapper(callable_patch)
            assert _resolved_signature(
                inspect.unwrap(callable_patch), namespace
            ) == _resolved_signature(native_wrapper, namespace)
            actual = inspect.signature(callable_patch, follow_wrapped=False)
        else:
            actual = _resolved_signature(callable_patch, namespace)
        assert actual == expected
        if scope_name:
            original_callable = (
                original.__func__ if inspect.ismethod(original) else original
            )
            assert callable_patch is not original_callable
    if scope_name:
        assert getattr(binding, symbol) == original
    for module, name, original_value in auxiliary_bindings:
        assert getattr(module, name) == original_value
