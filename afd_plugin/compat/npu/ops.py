# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: Loader for plugin-owned Ascend custom operators.
# Create: 2026-05-25
# Note: Async startup resolves the ACLNN execution and workspace symbols before HCCL
#       initialization.
# History: 2026-05-25 create
"""Loader for plugin-owned Ascend custom operators."""

from __future__ import annotations

import ctypes
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    import torch

AFD_ASCEND_OPS_NAMESPACE = "afd_ascend"
AFD_ASCEND_VENDOR_NAME = "afd-plugin"
AFD_CUST_OPAPI_ENV = "AFD_CUST_OPAPI_LIB_PATH"
_A5_CUST_OPAPI_NAME = "libafd_cust_opapi.so"
_AFD_ASYNC_OPAPI_NAME = "libafd_async_opapi.so"
AFD_ASYNC_OP_NAMESPACE = AFD_ASCEND_OPS_NAMESPACE
AFD_ASYNC_DISPATCH_SEND = "afd_async_dispatch_send"
AFD_ASYNC_DISPATCH_RECV = "afd_async_dispatch_recv"
AFD_ASYNC_COMBINE_SEND = "afd_async_combine_send"
AFD_ASYNC_COMBINE_RECV = "afd_async_combine_recv"
_AFD_ASYNC_REGISTERED_SCHEMAS = (
    ("afd_async_dispatch_send_arch35", 23, 1, "send_status"),
    ("afd_async_dispatch_recv_arch35", 28, 3, "recv_src_metadata"),
    ("afd_async_combine_send_arch35", 22, 1, "completion"),
    ("afd_async_combine_recv_arch35", 24, 5, "return_progress"),
)


def get_afd_cann_vendor_path() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / "_cann_ops_custom"
        / "vendors"
        / AFD_ASCEND_VENDOR_NAME
    )


def get_afd_cust_opapi_path() -> Path:
    lib_dir = get_afd_cann_vendor_path() / "op_api" / "lib"
    for name in (_AFD_ASYNC_OPAPI_NAME, _A5_CUST_OPAPI_NAME):
        if (lib_dir / name).is_file():
            return lib_dir / name
    return lib_dir / "libcust_opapi.so"


def prepare_afd_ascend950_vendor() -> bool:
    """Publish the A5 wheel's private API before Ascend loads custom operators."""
    library = get_afd_cust_opapi_path()
    if library.name not in (_AFD_ASYNC_OPAPI_NAME, _A5_CUST_OPAPI_NAME):
        return False
    configured = os.environ.get(AFD_CUST_OPAPI_ENV)
    if (
        configured
        and (
            library.name == _AFD_ASYNC_OPAPI_NAME
            or Path(configured).name == _AFD_ASYNC_OPAPI_NAME
        )
        and Path(configured).resolve() != library.resolve()
    ):
        raise RuntimeError(
            f"{AFD_CUST_OPAPI_ENV}={configured} conflicts with "
            f"the packaged API {library}"
        )
    vendor = str(get_afd_cann_vendor_path())
    # Native vendors provide operators such as SwigluGroupQuant and must keep
    # their lookup priority. The AFD dispatcher opens its own API by full path.
    entries = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)
    entries = [entry for entry in entries if entry and entry != vendor]
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join([*entries, vendor])
    os.environ[AFD_CUST_OPAPI_ENV] = str(library)
    return True


def _prepend_env_path(name: str, path: Path) -> None:
    path_str = str(path)
    current = os.environ.get(name, "")
    entries = [entry for entry in current.split(os.pathsep) if entry]
    if path_str in entries:
        return
    os.environ[name] = os.pathsep.join([path_str, *entries])


def ensure_afd_custom_opp_env() -> None:
    if prepare_afd_ascend950_vendor():
        return
    vendor_dir = get_afd_cann_vendor_path()
    if not vendor_dir.exists():
        return

    _prepend_env_path("ASCEND_CUSTOM_OPP_PATH", vendor_dir)
    op_api_lib = vendor_dir / "op_api" / "lib"
    if op_api_lib.exists():
        _prepend_env_path("LD_LIBRARY_PATH", op_api_lib)
    cust_opapi = get_afd_cust_opapi_path()
    if cust_opapi.exists():
        os.environ[AFD_CUST_OPAPI_ENV] = str(cust_opapi)


def _assert_afd_namespace_registered(torch: object) -> None:
    ops = vars(torch)["ops"]
    _ = ops.afd_ascend.a2e
    _ = ops.afd_ascend.e2a


#: Argument count of the operator once the MXFP8 arguments are present. The transport
#: calls it positionally, so a shorter schema means those names live elsewhere.
A2E_MXFP8_ARGUMENT_COUNT: Final = 14


def a2e_accepts_mxfp8_arguments() -> bool | None:
    """Whether the loaded ``a2e`` operator can be called with the MXFP8 pair.

    Three answers rather than two, because the callers need different messages:

    ``False``
        The operators could not be loaded, or the schema does not have the expected
        argument count and trailing pair by name, type and position. This build cannot
        run the quantized transport.
    ``None``
        The operators loaded but no schema is exposed. Treating that as "unsupported"
        would hide a working build; treating it as "supported" would enable a transport
        nobody verified. The caller refuses and says it cannot confirm.
    ``True``
        The schema matches the input interface this transport calls. It says nothing
        about the **output** surface: the sixth return value cannot be seen in a schema
        whose returns are declared as ``Tensor[]``, so the receive path checks it at run
        time.

    The check reads ``a2e.default._schema.arguments`` rather than the rendered schema
    text: the text spells the optional as ``Tensor?`` while the argument's own type
    spells it ``Optional[Tensor]``, and the text does not mark keyword-only arguments.
    """

    try:
        ensure_cam_p2p_ops_available()
        import torch
    except (ImportError, OSError, RuntimeError):
        # Missing extension, missing torch, or a torch that cannot load its libraries.
        return False
    packet = getattr(getattr(torch, "ops", None), "afd_ascend", None)
    packet = getattr(packet, "a2e", None) if packet is not None else None
    if packet is None:
        return False
    default = getattr(packet, "default", None)
    schema = getattr(default, "_schema", None) if default is not None else None
    if schema is None:
        return None
    arguments = list(getattr(schema, "arguments", ()))
    if len(arguments) != A2E_MXFP8_ARGUMENT_COUNT:
        return False
    scale_argument, mode_argument = arguments[-2:]
    if scale_argument.name != "x_scale" or mode_argument.name != "quant_mode":
        return False
    if scale_argument.kwarg_only or mode_argument.kwarg_only:
        # The transport passes both positionally, so keyword-only fails the call.
        return False
    # ``List[Tensor]`` also has ``getElementType()``; only the optional wrapper lets the
    # FFN side pass ``None``.
    if not isinstance(scale_argument.type, torch.OptionalType):
        return False
    if not isinstance(scale_argument.type.getElementType(), torch.TensorType):
        return False
    return isinstance(mode_argument.type, torch.IntType)


def _assert_afd_async_namespace_registered(torch: object) -> None:
    ops = vars(torch)["ops"]
    operators = (
        ops.afd_ascend.afd_async_dispatch_send,
        ops.afd_ascend.afd_async_dispatch_recv,
        ops.afd_ascend.afd_async_combine_send,
        ops.afd_ascend.afd_async_combine_recv,
    )
    for operator in operators:
        schema = operator.default._schema
        arguments = {arg.name for arg in schema.arguments}
        if not {"comm_args", "group_name"} <= arguments:
            raise RuntimeError(
                f"{schema.name} has an incompatible ABI. CAMAsyncAFDConnector "
                "requires the compact comm_args/group_name operators."
            )


def uses_afd_async_registered_buffers() -> bool:
    """Identify the 950 package during admission and its extension after loading."""
    extension = sys.modules.get("afd_plugin._C_ascend")
    if extension is None:
        return get_afd_cust_opapi_path().name == _AFD_ASYNC_OPAPI_NAME
    return bool(getattr(extension, "uses_afd_async_registered_buffers", False))


def _check_afd_async_registered(torch: object) -> None:
    try:
        import deep_ep
    except ImportError as exc:
        raise RuntimeError("Ascend 950 requires the matching AFD DeepEP owner") from exc
    if not hasattr(deep_ep, "AFDBuffer"):
        raise RuntimeError("Ascend 950 requires a DeepEP build exporting AFDBuffer")
    namespace = vars(torch)["ops"].afd_async_op_lib
    for name, arity, outputs, marker in _AFD_ASYNC_REGISTERED_SCHEMAS:
        schema = getattr(namespace, name).default._schema
        args = {a.name for a in schema.arguments}
        if (
            len(schema.arguments) != arity
            or len(schema.returns) != outputs
            or not {"context", "group_ep", marker} <= args
        ):
            raise RuntimeError(
                f"Incompatible AFD_ASYNC registered-buffer ABI: {schema}"
            )


@lru_cache(maxsize=1)
def ensure_cam_p2p_ops_available() -> None:
    """Import the custom operators used by ``CAMP2pAFDConnector``.

    The extension is optional at package import time.  It is built by default
    in an Ascend environment unless ``AFD_BUILD_ASCEND_OPS=0`` is set.
    """

    ensure_afd_custom_opp_env()
    try:
        import torch

        if (
            get_afd_cust_opapi_path().name == _AFD_ASYNC_OPAPI_NAME
            and "afd_plugin._C_ascend" not in sys.modules
            and (
                hasattr(torch.ops.afd_async_op_lib, AFD_ASYNC_DISPATCH_SEND)
                or any(
                    hasattr(torch.ops.afd_async_op_lib, op[0])
                    for op in _AFD_ASYNC_REGISTERED_SCHEMAS
                )
            )
        ):
            raise RuntimeError(
                "An external AFD_ASYNC dispatcher already owns the AFD schemas"
            )
        import afd_plugin._C_ascend  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "CAMP2P Ascend custom ops are not available. Build the package with "
            "Ascend ops enabled in a torch-npu/CANN environment.",
        ) from exc
    library = get_afd_cust_opapi_path()
    packaged = library.name == _AFD_ASYNC_OPAPI_NAME
    extension = sys.modules["afd_plugin._C_ascend"]
    loaded = bool(getattr(extension, "uses_afd_async_registered_buffers", False))
    configured = os.environ.get(AFD_CUST_OPAPI_ENV)
    if loaded != packaged or (
        configured and (Path(configured).name == _AFD_ASYNC_OPAPI_NAME) != loaded
    ):
        raise RuntimeError(
            f"Incompatible Ascend extension and vendor: registered_buffers={loaded}, "
            f"packaged API={library}, {AFD_CUST_OPAPI_ENV}={configured}. "
            "Install one matching wheel and vendor on all ranks."
        )
    _assert_afd_namespace_registered(torch)


def ensure_afd_ascend_ops_loaded() -> None:
    """Backward-compatible alias for the CAMP2P custom-op loader."""

    ensure_cam_p2p_ops_available()


def has_afd_ascend_ops() -> bool:
    try:
        ensure_cam_p2p_ops_available()
    except RuntimeError:
        return False
    return True


@lru_cache(maxsize=2)
def ensure_afd_async_ops_available(*, cam_v2: bool = False) -> None:
    """Resolve the matching transport before constructing the HCCL domain."""
    ensure_cam_p2p_ops_available()
    import torch

    if cam_v2:
        # V2 owns its endpoints in _C_ascend and never uses V1 deep_ep.AFDBuffer.
        from afd_plugin import _C_ascend
        from afd_plugin.connectors.npu.async_cam_runtime.cam_v2_a5_pd_session import (
            _configure_provider,
        )

        if not hasattr(_C_ascend, "CamV2Owner"):
            raise RuntimeError(
                "Rebuild the Ascend 950 extension with AFD_CAM_V2_ENABLE=1"
            )
        _configure_provider()
        # The native resolver checks ABI markers and the defining DSO of each export.
        _C_ascend.resolve_v2_operator_providers()
        for op in ("dispatch_send", "dispatch_recv", "combine_send", "combine_recv"):
            name = f"afd_async_op_lib::afd_async_{op}_arch35_v2"
            if not torch._C._dispatch_has_kernel_for_dispatch_key(name, "PrivateUse1"):
                raise RuntimeError(f"Missing CAM V2 NPU implementation for {name}")
        return

    try:
        if uses_afd_async_registered_buffers():
            _check_afd_async_registered(torch)
        else:
            _assert_afd_async_namespace_registered(torch)
    except AttributeError as exc:
        raise RuntimeError(
            "Async CAM requires the four target-specific afd_async operators "
            "(afd_async_op_lib with _arch35 on 950, afd_ascend on 910C). "
            "Rebuild the AFD extension."
        ) from exc

    # The bindings open the configured vendor by path, or libopapi.so when
    # none is configured. A rebuilt extension alone cannot verify its vendor.
    path = os.environ.get(AFD_CUST_OPAPI_ENV) or "libopapi.so"
    if uses_afd_async_registered_buffers() and Path(path).name != _AFD_ASYNC_OPAPI_NAME:
        raise RuntimeError(f"Ascend 950 requires {_AFD_ASYNC_OPAPI_NAME}, got {path}")
    try:
        library = ctypes.CDLL(path)
    except OSError as exc:
        raise RuntimeError(
            f"Async CAM could not load the ACLNN library {path}: {exc}"
        ) from exc
    missing = [
        symbol
        for op in (
            "aclnnAfdAsyncDispatchSend",
            "aclnnAfdAsyncDispatchRecv",
            "aclnnAfdAsyncCombineSend",
            "aclnnAfdAsyncCombineRecv",
        )
        for symbol in (op, op + "GetWorkspaceSize")
        if not hasattr(library, symbol)
    ]
    if missing:
        raise RuntimeError(
            f"Async CAM ACLNN library {path} is missing {', '.join(missing)}. "
            "Rebuild the matching AFD vendor package with AFD_SKIP_ACLNN_BUILD=0."
        )


def ensure_push_graph_recovery_available() -> None:
    """Fail closed on a partial Python, binding or A3 vendor upgrade."""
    import torch

    schema = torch.ops.afd_ascend.afd_async_dispatch_recv.default._schema
    if not any(arg.name == "empty_layer_id" for arg in schema.arguments):
        raise RuntimeError("Rebuild the AFD AsyncPush extension for graph recovery")
    path = os.environ.get(AFD_CUST_OPAPI_ENV) or "libopapi.so"
    vendor = ctypes.CDLL(path)
    for op in ("DispatchSend", "DispatchRecv", "CombineSend"):
        symbol = f"aclnnAfdAsync{op}GraphRecoveryV1"
        if not hasattr(vendor, symbol) or getattr(vendor, symbol)() != 1:
            raise RuntimeError(f"Rebuild AFD vendor package: {path} lacks {symbol}")


# Public spellings used by older connector integrations.
ensure_cam_async_ops_available = ensure_afd_async_ops_available
CAM_COMBINE_RECV = AFD_ASYNC_COMBINE_RECV
CAM_COMBINE_SEND = AFD_ASYNC_COMBINE_SEND
CAM_DISPATCH_RECV = AFD_ASYNC_DISPATCH_RECV
CAM_DISPATCH_SEND = AFD_ASYNC_DISPATCH_SEND
CAM_OP_NAMESPACE = AFD_ASYNC_OP_NAMESPACE


@lru_cache(maxsize=1)
def ensure_mega_ops_available() -> torch.library.Library:
    """Load Mega and retain its torch registrations for the process lifetime."""
    ensure_afd_custom_opp_env()
    if not get_afd_cust_opapi_path().is_file():
        raise RuntimeError(
            "AFD Mega custom operators are missing. Build with "
            "AFD_BUILD_ASCEND_OPS=1 SOC_VERSION=950 in a torch-npu/CANN environment."
        )
    try:
        import torch
        import torch_npu  # noqa: F401

        from afd_plugin import _C_afd_async_mega
    except ImportError as exc:
        raise RuntimeError(
            "AFD Mega bindings are unavailable. Rebuild with "
            "AFD_BUILD_ASCEND_OPS=1 SOC_VERSION=950."
        ) from exc

    # CAM registers its operators in C++ via TORCH_LIBRARY macros; the CANN-derived
    # Mega bindings only export pybind functions, so register their schemas,
    # Meta and PrivateUse1 impls here. FRAGMENT coexists with CAM; the cached
    # return value keeps the Library alive so the operators stay registered.
    library = torch.library.Library(AFD_ASCEND_OPS_NAMESPACE, "FRAGMENT")

    # Mega schema/Meta adapters below retain their source license:
    # Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under CANN OSL v2.

    library.define(
        "afd_async_atten_send(Tensor(a!) context, Tensor x, Tensor topk_ids, "
        "Tensor topk_weights, int[] configuration, int[] dp_ranks, "
        "float[] activation_parameters, int layer_index=0)"
        " -> (Tensor, Tensor, Tensor)"
    )

    def atten_send_meta(
        context,
        x,
        topk_ids,
        topk_weights,
        configuration,
        dp_ranks,
        activation_parameters,
        layer_index=0,
    ):
        tokens = configuration[13] if configuration[12] else 0
        return (
            context.new_empty((tokens, configuration[4]), dtype=torch.uint8),
            context.new_empty(
                (tokens, (configuration[4] + 63) // 64 * 2), dtype=torch.uint8
            ),
            context.new_empty((1,), dtype=torch.int32),
        )

    library.impl("afd_async_atten_send", atten_send_meta, "Meta")
    library.impl(
        "afd_async_atten_send",
        _C_afd_async_mega.afd_async_atten_send,
        "PrivateUse1",
    )

    library.define(
        "afd_async_atten_recv(Tensor(a!) context, Tensor topk_ids, "
        "Tensor topk_weights, Tensor snapshot_data, Tensor snapshot_scales, "
        "Tensor[] shared_weight1, Tensor[] shared_weight2, "
        "Tensor[] shared_scales1, Tensor[] shared_scales2, "
        "int[] configuration, int[] dp_ranks, float[] activation_parameters)"
        " -> (Tensor, Tensor)"
    )

    def atten_recv_meta(
        context,
        topk_ids,
        topk_weights,
        snapshot_data,
        snapshot_scales,
        shared_weight1,
        shared_weight2,
        shared_scales1,
        shared_scales2,
        configuration,
        dp_ranks,
        activation_parameters,
    ):
        return (
            context.new_empty(
                (configuration[13], configuration[4]), dtype=torch.bfloat16
            ),
            context.new_empty((1,), dtype=torch.int32),
        )

    library.impl("afd_async_atten_recv", atten_recv_meta, "Meta")
    library.impl(
        "afd_async_atten_recv",
        _C_afd_async_mega.afd_async_atten_recv,
        "PrivateUse1",
    )

    library.define(
        "afd_async_mega_ffn(Tensor(a!) context, Tensor[] weight1, "
        "Tensor[] weight2, Tensor[] weight_scales1, Tensor[] weight_scales2, "
        "int[] configuration, float[] activation_parameters) -> Tensor"
    )

    def mega_ffn_meta(
        context,
        weight1,
        weight2,
        weight_scales1,
        weight_scales2,
        configuration,
        activation_parameters,
    ):
        return context.new_empty(
            (configuration[2] // configuration[1],), dtype=torch.int32
        )

    library.impl("afd_async_mega_ffn", mega_ffn_meta, "Meta")
    library.impl(
        "afd_async_mega_ffn",
        _C_afd_async_mega.afd_async_mega_ffn,
        "PrivateUse1",
    )

    return library


__all__ = [
    "a2e_accepts_mxfp8_arguments",
    "AFD_ASCEND_OPS_NAMESPACE",
    "AFD_ASCEND_VENDOR_NAME",
    "AFD_CUST_OPAPI_ENV",
    "AFD_ASYNC_COMBINE_RECV",
    "AFD_ASYNC_COMBINE_SEND",
    "AFD_ASYNC_DISPATCH_RECV",
    "AFD_ASYNC_DISPATCH_SEND",
    "AFD_ASYNC_OP_NAMESPACE",
    "CAM_COMBINE_RECV",
    "CAM_COMBINE_SEND",
    "CAM_DISPATCH_RECV",
    "CAM_DISPATCH_SEND",
    "CAM_OP_NAMESPACE",
    "ensure_afd_ascend_ops_loaded",
    "ensure_afd_async_ops_available",
    "ensure_cam_async_ops_available",
    "ensure_mega_ops_available",
    "ensure_cam_p2p_ops_available",
    "get_afd_cann_vendor_path",
    "get_afd_cust_opapi_path",
    "has_afd_ascend_ops",
    "prepare_afd_ascend950_vendor",
]
