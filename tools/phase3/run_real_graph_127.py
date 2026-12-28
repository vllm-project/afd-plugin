#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

DEFAULT_CANDIDATE = Path(
    "/tmp/p3_cam_v2_127_0/artifacts/candidate/libafd_async_opapi_v2.so"
)
EXPECTED_SHA256 = "ef1a164802ed24765f2370af734ab01ec93b229bd45284f0d99e430a609cdf63"
EXPECTED_ABI_ID = 0x43414D5632475231
CANDIDATE_NAME = "libafd_async_opapi_v2.so"

# Frozen CAM V2 graph operator constants for Flash / world=4 (2 A + 2 F).
PHYSICAL_RANKS = 4
RANK = 0
CAPACITY_TOKENS = 128
MAX_TOKENS_PER_RANK = 32768
HIDDEN = 4096
TOPK = 6
EXPECTED_F_MASK = 1  # F ordinal 0 only.

NATIVE_WORKSPACE_BYTES = 10 * 1024 * 1024
DEVICE_CONTEXT_BYTES = 36872
DISPATCH_CONTROL_BYTES = 16 * 2304
ISSUE_DOMAIN_BYTES = 128
TXN_CELL_BYTES = 128
RETURN_CONTROL_BYTES = 512


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


# Mirrors afd_native_capacity.h for the smallest valid world (world=4, Flash).
ROUTE_METADATA_BYTES = align_up(
    align_up(TOPK * 8, 32) + TOPK * 4 + 4, 32
)
DISPATCH_BUFFER_BYTES = (
    PHYSICAL_RANKS
    * MAX_TOKENS_PER_RANK
    * (HIDDEN * 2 + ROUTE_METADATA_BYTES)
)
RETURN_RECORD_BYTES = HIDDEN * 2 + align_up(TOPK * 4, 32)
RETURN_BUFFER_BYTES = (
    min(PHYSICAL_RANKS, TOPK) * MAX_TOKENS_PER_RANK * RETURN_RECORD_BYTES
)
REGISTERED_BUFFER_BYTES = max(DISPATCH_BUFFER_BYTES, RETURN_BUFFER_BYTES)

# aclDataType / aclFormat values from CANN acl_base_rt.h.
ACL_FLOAT = 0
ACL_INT32 = 3
ACL_UINT8 = 4
ACL_INT16 = 6
ACL_INT64 = 9
ACL_BF16 = 27
ACL_FORMAT_ND = 2

ACLNN_SUCCESS = 0

C_VOID_P = ctypes.c_void_p
C_UINT64 = ctypes.c_uint64
C_INT64 = ctypes.c_int64
C_INT = ctypes.c_int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mapped_paths() -> list[Path]:
    result: list[Path] = []
    with open("/proc/self/maps", "r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            fields = line.rstrip().split(maxsplit=5)
            if len(fields) != 6 or not fields[5].startswith("/"):
                continue
            raw = fields[5].replace("\\040", " ")
            try:
                path = Path(raw).resolve()
            except OSError:
                path = Path(raw)
            if path not in result:
                result.append(path)
    return result


def is_path_mapped(expected: Path) -> bool:
    return expected in mapped_paths()


class ProbeFailure(RuntimeError):
    pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lib", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--expect-retired", action="store_true")
    parser.add_argument("--replays", type=int, default=4)
    args = parser.parse_args()

    result = {
        "abi_id": None,
        "maps_verified": False,
        "ds_ws_status": None,
        "ds_ws_size": None,
        "ds_launch_status": None,
        "cr_ws_status": None,
        "cr_ws_size": None,
        "cr_launch_status": None,
        "replay_count": 0,
        "domain_before": None,
        "domain_after": None,
        "cell_snapshot": None,
        "pass": False,
        "overall": "FAIL",
        "first_rejection": None,
        "details": {
            "candidate_lib": str(args.lib),
            "candidate_sha256": None,
            "configured_replays": args.replays,
            "test_stimulus": {
                "valid_tokens": 0,
                "expected_f_mask": EXPECTED_F_MASK,
                "return_control": (
                    "The host seeds ReturnControl sector 0 with the exact next "
                    "generation before every graph replay. This lets the real CR "
                    "kernel validate and complete without an F-side peer; it is "
                    "not an F-side kernel execution or an end-to-end proof."
                ),
                "mocking": False,
            },
            "acl_errors": [],
            "cleanup_errors": [],
        },
    }

    def reject(reason: str) -> None:
        if result["first_rejection"] is None:
            result["first_rejection"] = reason
        result["details"]["acl_errors"].append(reason)

    if args.replays < 1:
        reject("invalid --replays: must be >= 1")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 2

    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != "0":
        reject(
            "ASCEND_RT_VISIBLE_DEVICES must be exactly '0'; refusing to touch "
            "an unverified card"
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 2

    if os.environ.get("LD_PRELOAD"):
        reject("LD_PRELOAD must be unset for this provenance probe")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 2

    candidate = args.lib.resolve()
    result["details"]["candidate_lib"] = str(candidate)

    torch = None
    npu = None
    graph = None
    capture_stream = None
    backings: dict[str, object] = {}
    tensor_handles: list[tuple[str, int]] = []
    executors: list[tuple[str, int]] = []
    workspaces: list[object] = []

    try:
        if not candidate.is_file():
            raise ProbeFailure(f"candidate library not found: {candidate}")

        actual_sha = sha256_file(candidate)
        result["details"]["candidate_sha256"] = actual_sha
        if actual_sha != EXPECTED_SHA256:
            raise ProbeFailure(
                f"candidate SHA-256 mismatch: got {actual_sha}, "
                f"expected {EXPECTED_SHA256}"
            )

        # The built candidate kernel package sits next to the candidate source
        # tree. CANN needs this before libopapi/ACL runtime initialization.
        build_root = candidate.parents[2]
        candidate_vendor = (
            build_root
            / "candidate"
            / "afd_plugin"
            / "_cann_ops_custom_v2"
            / "vendors"
            / "afd-plugin-v2"
        )
        vendor_override = os.environ.get("AFD_CAM_V2_VENDOR")
        vendor = (
            Path(vendor_override).resolve()
            if vendor_override
            else candidate_vendor
        )
        if not vendor.is_dir():
            raise ProbeFailure(
                f"candidate custom-op vendor directory not found: {vendor}"
            )
        old_custom = [
            entry
            for entry in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(
                os.pathsep
            )
            if entry
        ]
        if str(vendor) not in old_custom:
            old_custom.insert(0, str(vendor))
        os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join(old_custom)
        os.environ["AFD_CUST_OPAPI_LIB_PATH"] = str(candidate)

        os.RTLD_NOW
        rtld_now = os.RTLD_NOW
        rtld_global = getattr(os, "RTLD_GLOBAL", 0)
        rtld_local = getattr(os, "RTLD_LOCAL", 0)

        # aclCreateTensor/aclDestroyTensor/aclCreateIntArray live in
        # libnnopbase.so in CANN 9.3.0.P036. Load it before libopapi.
        acl = ctypes.CDLL("libascendcl.so", mode=rtld_now | rtld_global)
        nn = ctypes.CDLL("libnnopbase.so", mode=rtld_now | rtld_global)
        ctypes.CDLL("libopapi.so", mode=rtld_now | rtld_global)

        preexisting = [
            path
            for path in mapped_paths()
            if path.name == CANDIDATE_NAME
        ]
        if preexisting:
            raise ProbeFailure(
                "another libafd_async_opapi_v2.so is already mapped before "
                f"loading the candidate: {[str(p) for p in preexisting]}"
            )

        lib = ctypes.CDLL(str(candidate), mode=rtld_now | rtld_local)

        result["maps_verified"] = is_path_mapped(candidate)
        if not result["maps_verified"]:
            raise ProbeFailure(
                f"candidate path is absent from /proc/self/maps: {candidate}"
            )

        abi_fn = lib.afdCamV2GraphReplayAbiId
        abi_fn.restype = C_UINT64
        abi_fn.argtypes = []
        abi_value = int(abi_fn())
        result["abi_id"] = f"0x{abi_value:016x}"
        result["abi_id_int"] = abi_value
        if abi_value != EXPECTED_ABI_ID:
            raise ProbeFailure(
                f"ABI marker mismatch: got 0x{abi_value:016x}, "
                f"expected 0x{EXPECTED_ABI_ID:016x}"
            )

        ds_get = lib.aclnnAfdCamV2DispatchSendGraphGetWorkspaceSize
        ds_run = lib.aclnnAfdCamV2DispatchSendGraph
        cr_get = lib.aclnnAfdCamV2CombineRecvGraphGetWorkspaceSize
        cr_run = lib.aclnnAfdCamV2CombineRecvGraph

        workspace_size_ptr = ctypes.POINTER(C_UINT64)
        executor_ptr = ctypes.POINTER(C_VOID_P)

        ds_get.restype = C_INT
        ds_get.argtypes = (
            [C_VOID_P] * 11
            + [C_INT64] * 8
            + [C_VOID_P] * 3
            + [workspace_size_ptr, executor_ptr]
        )
        ds_run.restype = C_INT
        ds_run.argtypes = [C_VOID_P, C_UINT64, C_VOID_P, C_VOID_P]

        cr_get.restype = C_INT
        cr_get.argtypes = (
            [C_VOID_P] * 5
            + [C_INT64] * 6
            + [C_VOID_P] * 2
            + [workspace_size_ptr, executor_ptr]
        )
        cr_run.restype = C_INT
        cr_run.argtypes = [C_VOID_P, C_UINT64, C_VOID_P, C_VOID_P]

        acl_create_tensor = nn.aclCreateTensor
        acl_create_tensor.restype = C_VOID_P
        acl_create_tensor.argtypes = [
            ctypes.POINTER(C_INT64),  # viewDims
            C_UINT64,                 # viewDimsNum
            C_INT,                    # aclDataType
            ctypes.POINTER(C_INT64),  # viewStrides
            C_INT64,                  # storageOffset
            C_INT,                    # aclFormat
            ctypes.POINTER(C_INT64),  # storageDims
            C_UINT64,                 # storageDimsNum
            C_VOID_P,                 # storageData
        ]

        acl_destroy_tensor = nn.aclDestroyTensor
        acl_destroy_tensor.restype = C_INT
        acl_destroy_tensor.argtypes = [C_VOID_P]

        acl_destroy_executor = nn.aclDestroyAclOpExecutor
        acl_destroy_executor.restype = C_INT
        acl_destroy_executor.argtypes = [C_VOID_P]

        acl.aclGetRecentErrMsg.restype = ctypes.c_char_p
        acl.aclGetRecentErrMsg.argtypes = []

        def recent_error() -> str:
            raw = acl.aclGetRecentErrMsg()
            if not raw:
                return ""
            return raw.decode("utf-8", errors="replace").strip()

        def note_acl_status(scope: str, status: int) -> None:
            if status == ACLNN_SUCCESS:
                return
            unsigned = status & 0xFFFFFFFF
            message = recent_error()
            suffix = f": {message}" if message else ""
            reject(f"{scope} returned {status} (0x{unsigned:08x}){suffix}")

        def make_acl_tensor(
            name: str,
            backing: object,
            acl_dtype: int,
            shape: tuple[int, ...],
        ) -> int:
            backings[name] = backing
            dims = (C_INT64 * len(shape))(*shape)
            strides_values: list[int] = []
            stride = 1
            for dim in reversed(shape):
                strides_values.append(stride)
                stride *= dim
            strides = (C_INT64 * len(shape))(*reversed(strides_values))
            ptr = ctypes.c_void_p(int(backing.data_ptr()))
            handle = acl_create_tensor(
                dims,
                len(shape),
                acl_dtype,
                strides,
                0,
                ACL_FORMAT_ND,
                dims,
                len(shape),
                ptr,
            )
            if not handle:
                raise ProbeFailure(f"aclCreateTensor returned NULL for {name}")
            tensor_handles.append((name, int(handle)))
            return int(handle)

        # ACL/custom-op binaries are fully loaded from the candidate before
        # importing torch_npu, so no installed AFD provider can shadow them.
        import torch as torch_module
        import torch_npu  # noqa: F401

        torch = torch_module
        npu = torch.npu
        npu.set_device(0)

        device_name = npu.get_device_name(0)
        result["details"]["device_name"] = device_name
        if "950DT" not in device_name or "9582" not in device_name:
            raise ProbeFailure(
                f"unexpected visible device 0: {device_name!r}; expected "
                "Ascend950DT_9582"
            )

        if not is_path_mapped(candidate):
            result["maps_verified"] = False
            raise ProbeFailure(
                "candidate mapping changed after torch_npu initialization"
            )
        result["maps_verified"] = True

        device = "npu:0"

        # Backing tensors whose ACL metadata is uint8[128]/uint8[512] are int64
        # tensors so the test can read them conveniently without reinterpret ops.
        domain_cpu = torch.zeros(16, dtype=torch.int64)
        domain_cpu[0] = 1  # Quiescent initial arm: next_generation = 1.

        cell_cpu = torch.zeros(16, dtype=torch.int64)

        return_cpu = torch.zeros(64, dtype=torch.int64)
        return_cpu[0] = 1  # In case capture itself executes, expect gen 1.

        valid_cpu = torch.zeros(1, dtype=torch.int32)

        domain_u64 = domain_cpu.to(device)
        txn_cell_u64 = cell_cpu.to(device)
        return_control_u64 = return_cpu.to(device)
        valid_tokens = valid_cpu.to(device)

        handles: dict[str, int] = {}
        handles["x"] = make_acl_tensor(
            "x",
            torch.zeros(
                (CAPACITY_TOKENS, HIDDEN), dtype=torch.bfloat16, device=device
            ),
            ACL_BF16,
            (CAPACITY_TOKENS, HIDDEN),
        )
        handles["sf"] = make_acl_tensor(
            "sf",
            torch.zeros((1, 1), dtype=torch.int16, device=device),
            ACL_INT16,
            (1, 1),
        )
        handles["topk_idx"] = make_acl_tensor(
            "topk_idx",
            torch.zeros((CAPACITY_TOKENS, TOPK), dtype=torch.int64, device=device),
            ACL_INT64,
            (CAPACITY_TOKENS, TOPK),
        )
        handles["topk_weights"] = make_acl_tensor(
            "topk_weights",
            torch.zeros((CAPACITY_TOKENS, TOPK), dtype=torch.float32, device=device),
            ACL_FLOAT,
            (CAPACITY_TOKENS, TOPK),
        )
        handles["recv_buffer"] = make_acl_tensor(
            "recv_buffer",
            torch.zeros(REGISTERED_BUFFER_BYTES, dtype=torch.uint8, device=device),
            ACL_UINT8,
            (REGISTERED_BUFFER_BYTES,),
        )
        handles["native_workspace"] = make_acl_tensor(
            "native_workspace",
            torch.zeros(NATIVE_WORKSPACE_BYTES, dtype=torch.uint8, device=device),
            ACL_UINT8,
            (NATIVE_WORKSPACE_BYTES,),
        )
        handles["device_context"] = make_acl_tensor(
            "device_context",
            torch.zeros(DEVICE_CONTEXT_BYTES, dtype=torch.uint8, device=device),
            ACL_UINT8,
            (DEVICE_CONTEXT_BYTES,),
        )
        handles["control"] = make_acl_tensor(
            "control",
            torch.zeros(DISPATCH_CONTROL_BYTES, dtype=torch.uint8, device=device),
            ACL_UINT8,
            (DISPATCH_CONTROL_BYTES,),
        )
        handles["issue_domain"] = make_acl_tensor(
            "issue_domain",
            domain_u64,
            ACL_UINT8,
            (ISSUE_DOMAIN_BYTES,),
        )
        handles["txn_cell"] = make_acl_tensor(
            "txn_cell",
            txn_cell_u64,
            ACL_UINT8,
            (TXN_CELL_BYTES,),
        )
        handles["valid_tokens"] = make_acl_tensor(
            "valid_tokens",
            valid_tokens,
            ACL_INT32,
            (1,),
        )
        handles["metadata_send_buffer"] = make_acl_tensor(
            "metadata_send_buffer",
            torch.zeros(
                (CAPACITY_TOKENS, ROUTE_METADATA_BYTES),
                dtype=torch.uint8,
                device=device,
            ),
            ACL_UINT8,
            (CAPACITY_TOKENS, ROUTE_METADATA_BYTES),
        )
        handles["dst_buffer_slot_idx"] = make_acl_tensor(
            "dst_buffer_slot_idx",
            torch.zeros((CAPACITY_TOKENS, TOPK), dtype=torch.int32, device=device),
            ACL_INT32,
            (CAPACITY_TOKENS, TOPK),
        )
        handles["dst_gsge_idx"] = make_acl_tensor(
            "dst_gsge_idx",
            torch.zeros((CAPACITY_TOKENS, TOPK), dtype=torch.int32, device=device),
            ACL_INT32,
            (CAPACITY_TOKENS, TOPK),
        )

        # CR-only views. return_control is backed by int64 but exposed as
        # uint8[512], exactly matching the registered AfdReturnControl ABI.
        handles["return_control"] = make_acl_tensor(
            "return_control",
            return_control_u64,
            ACL_UINT8,
            (RETURN_CONTROL_BYTES,),
        )
        handles["combined_x"] = make_acl_tensor(
            "combined_x",
            torch.zeros(
                (CAPACITY_TOKENS, HIDDEN), dtype=torch.bfloat16, device=device
            ),
            ACL_BF16,
            (CAPACITY_TOKENS, HIDDEN),
        )
        handles["combined_weights"] = make_acl_tensor(
            "combined_weights",
            torch.zeros((CAPACITY_TOKENS, TOPK), dtype=torch.float32, device=device),
            ACL_FLOAT,
            (CAPACITY_TOKENS, TOPK),
        )

        npu.synchronize()

        capture_stream = npu.Stream(device=device)
        raw_stream = capture_stream.npu_stream
        if raw_stream is None:
            raise ProbeFailure("torch.npu.Stream.npu_stream is NULL")
        stream_ptr = C_VOID_P(int(raw_stream))

        # Host-side ACLNN setup. The two launch calls themselves are captured.
        ds_ws_size = C_UINT64(0)
        ds_executor = C_VOID_P()
        ds_ws_status = int(
            ds_get(
                handles["x"],
                handles["sf"],
                handles["topk_idx"],
                handles["topk_weights"],
                handles["recv_buffer"],
                handles["native_workspace"],
                handles["device_context"],
                handles["control"],
                handles["issue_domain"],
                handles["txn_cell"],
                handles["valid_tokens"],
                PHYSICAL_RANKS,
                RANK,
                CAPACITY_TOKENS,
                1,   # sfTokenStride
                1,   # sfHiddenStride
                0,   # usePaSlot (DA)
                0,   # modelLayer
                0,   # paCommRoundTokens
                handles["metadata_send_buffer"],
                handles["dst_buffer_slot_idx"],
                handles["dst_gsge_idx"],
                ctypes.byref(ds_ws_size),
                ctypes.byref(ds_executor),
            )
        )
        result["ds_ws_status"] = ds_ws_status
        result["ds_ws_size"] = int(ds_ws_size.value)
        note_acl_status("DS GetWorkspaceSize", ds_ws_status)
        if ds_executor.value:
            executors.append(("DS", int(ds_executor.value)))
        elif ds_ws_status == ACLNN_SUCCESS:
            reject("DS GetWorkspaceSize returned success with NULL executor")

        cr_ws_size = C_UINT64(0)
        cr_executor = C_VOID_P()
        cr_ws_status = int(
            cr_get(
                handles["topk_idx"],
                handles["recv_buffer"],
                handles["device_context"],
                handles["return_control"],
                handles["txn_cell"],
                PHYSICAL_RANKS,
                RANK,
                CAPACITY_TOKENS,
                EXPECTED_F_MASK,
                0,  # retirePaSlot
                0,  # paCommRoundTokens
                handles["combined_x"],
                handles["combined_weights"],
                ctypes.byref(cr_ws_size),
                ctypes.byref(cr_executor),
            )
        )
        result["cr_ws_status"] = cr_ws_status
        result["cr_ws_size"] = int(cr_ws_size.value)
        note_acl_status("CR GetWorkspaceSize", cr_ws_status)
        if cr_executor.value:
            executors.append(("CR", int(cr_executor.value)))
        elif cr_ws_status == ACLNN_SUCCESS:
            reject("CR GetWorkspaceSize returned success with NULL executor")

        if (
            ds_ws_status != ACLNN_SUCCESS
            or cr_ws_status != ACLNN_SUCCESS
            or ds_executor.value is None
            or cr_executor.value is None
        ):
            raise ProbeFailure(
                "ACLNN workspace setup failed; launches were not attempted"
            )

        ds_workspace = (
            torch.empty(
                int(ds_ws_size.value), dtype=torch.uint8, device=device
            )
            if ds_ws_size.value
            else None
        )
        if ds_workspace is not None:
            workspaces.append(ds_workspace)

        cr_workspace = (
            torch.empty(
                int(cr_ws_size.value), dtype=torch.uint8, device=device
            )
            if cr_ws_size.value
            else None
        )
        if cr_workspace is not None:
            workspaces.append(cr_workspace)

        ds_ws_ptr = (
            C_VOID_P(int(ds_workspace.data_ptr()))
            if ds_workspace is not None
            else C_VOID_P()
        )
        cr_ws_ptr = (
            C_VOID_P(int(cr_workspace.data_ptr()))
            if cr_workspace is not None
            else C_VOID_P()
        )

        ds_exec_value = int(ds_executor.value)
        cr_exec_value = int(cr_executor.value)

        graph = npu.NPUGraph()
        try:
            with npu.graph(graph, stream=capture_stream):
                ds_launch_status = int(
                    ds_run(
                        ds_ws_ptr,
                        int(ds_ws_size.value),
                        C_VOID_P(ds_exec_value),
                        stream_ptr,
                    )
                )
                result["ds_launch_status"] = ds_launch_status
                note_acl_status("DS capture launch", ds_launch_status)

                cr_launch_status = int(
                    cr_run(
                        cr_ws_ptr,
                        int(cr_ws_size.value),
                        C_VOID_P(cr_exec_value),
                        stream_ptr,
                    )
                )
                result["cr_launch_status"] = cr_launch_status
                note_acl_status("CR capture launch", cr_launch_status)
        except Exception as exc:
            reject(f"torch.npu.graph capture failed: {type(exc).__name__}: {exc}")
            raise ProbeFailure("capture failed")

        if (
            result["ds_launch_status"] != ACLNN_SUCCESS
            or result["cr_launch_status"] != ACLNN_SUCCESS
        ):
            raise ProbeFailure("ACLNN launch returned a non-success status")

        def synchronize_capture_stream() -> None:
            assert capture_stream is not None
            capture_stream.synchronize()

        def read_domain() -> int:
            synchronize_capture_stream()
            return int(domain_u64.cpu().tolist()[0])

        def seed_return_control(generation: int) -> None:
            # Explicit test stimulus, outside the captured graph and fully
            # synchronized before replay.
            with npu.stream(capture_stream):
                return_control_u64[0].fill_(generation)
            synchronize_capture_stream()

        qmask = (1 << 64) - 1
        synchronize_capture_stream()
        result["domain_before"] = read_domain()
        if result["domain_before"] <= 0:
            raise ProbeFailure(
                f"issue domain is not armed: next_generation="
                f"{result['domain_before']}"
            )

        for _ in range(args.replays):
            expected = read_domain()
            if expected <= 0:
                raise ProbeFailure("issue domain became unarmed before replay")
            seed_return_control(expected)
            try:
                with npu.stream(capture_stream):
                    graph.replay()
                synchronize_capture_stream()
            except Exception as exc:
                reject(
                    f"graph replay {result['replay_count']} failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                break
            result["replay_count"] += 1

        result["domain_after"] = read_domain()

        words = [
            int(word) & qmask
            for word in txn_cell_u64.cpu().tolist()
        ]
        raw = b"".join(struct.pack("<Q", word) for word in words)
        base, phase, mode, reserved, issued, valid, error = struct.unpack(
            "<Q6I", raw[:32]
        )
        result["cell_snapshot"] = {
            "base_generation": base,
            "phase": phase,
            "mode": mode,
            "reserved_rounds": reserved,
            "issued_round": issued,
            "valid_tokens": valid,
            "error": error,
        }

    except ProbeFailure as exc:
        reject(str(exc))
    except Exception as exc:
        reject(f"unexpected {type(exc).__name__}: {exc}")
    finally:
        cleanup_errors: list[str] = result["details"]["cleanup_errors"]

        if torch is not None and npu is not None:
            try:
                npu.synchronize()
            except Exception as exc:
                cleanup_errors.append(
                    f"final synchronize failed: {type(exc).__name__}: {exc}"
                )

        if graph is not None:
            try:
                graph.reset()
            except Exception as exc:
                cleanup_errors.append(
                    f"NPUGraph.reset failed: {type(exc).__name__}: {exc}"
                )
            graph = None
            gc.collect()

        # Workspaces are created after executors and before capture.
        workspaces.clear()

        if "acl_destroy_executor" in locals():
            for executor_name, executor_value in reversed(executors):
                try:
                    status = int(
                        acl_destroy_executor(C_VOID_P(executor_value))
                    )
                    if status != ACLNN_SUCCESS:
                        cleanup_errors.append(
                            f"aclDestroyAclOpExecutor({executor_name}) "
                            f"returned {status}"
                        )
                except Exception as exc:
                    cleanup_errors.append(
                        f"destroy executor {executor_name} failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
            executors.clear()

        if capture_stream is not None:
            try:
                capture_stream.synchronize()
            except Exception as exc:
                cleanup_errors.append(
                    f"capture stream synchronize failed: "
                    f"{type(exc).__name__}: {exc}"
                )
            capture_stream = None
            gc.collect()

        if "acl_destroy_tensor" in locals():
            for tensor_name, handle in reversed(tensor_handles):
                try:
                    status = int(acl_destroy_tensor(C_VOID_P(handle)))
                    if status != ACLNN_SUCCESS:
                        cleanup_errors.append(
                            f"aclDestroyTensor({tensor_name}) returned {status}"
                        )
                except Exception as exc:
                    cleanup_errors.append(
                        f"destroy tensor {tensor_name} failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
            tensor_handles.clear()

        # Drop NPU backing tensors after every ACL wrapper that points at them.
        backings.clear()
        if torch is not None:
            gc.collect()

    if cleanup_errors and result["first_rejection"] is None:
        reject("cleanup error: " + cleanup_errors[0])

    if result["replay_count"] == args.replays and args.replays > 0:
        expected_domain = (
            int(result["domain_before"]) + int(result["replay_count"])
            if result["domain_before"] is not None
            else None
        )
        if result["domain_after"] != expected_domain:
            reject(
                "domain progression mismatch: "
                f"before={result['domain_before']} "
                f"replays={result['replay_count']} "
                f"after={result['domain_after']} "
                f"expected_after={expected_domain}"
            )

        expected_base = expected_domain - 1 if expected_domain is not None else None
        snapshot = result["cell_snapshot"]
        if snapshot is not None:
            expected_cell = {
                "base_generation": expected_base,
                "phase": 0 if args.expect_retired else 1,
                "mode": 1,           # DA
                "reserved_rounds": 1,
                "issued_round": 0,
                "valid_tokens": 0,
                "error": 0,
            }
            if snapshot != expected_cell:
                reject(
                    f"transaction cell mismatch: got {snapshot}, "
                    f"expected {expected_cell}"
                )
        else:
            reject("transaction cell snapshot is unavailable")

    if result["replay_count"] != args.replays:
        reject(
            f"completed {result['replay_count']} replays, expected "
            f"{args.replays}"
        )

    passed = (
        result["abi_id"] == f"0x{EXPECTED_ABI_ID:016x}"
        and result["maps_verified"] is True
        and result["ds_ws_status"] == ACLNN_SUCCESS
        and result["cr_ws_status"] == ACLNN_SUCCESS
        and result["ds_launch_status"] == ACLNN_SUCCESS
        and result["cr_launch_status"] == ACLNN_SUCCESS
        and result["replay_count"] == args.replays
        and isinstance(result["domain_before"], int)
        and isinstance(result["domain_after"], int)
        and result["domain_after"] - result["domain_before"] == args.replays
        and isinstance(result["cell_snapshot"], dict)
        and result["cell_snapshot"].get("base_generation")
        == result["domain_after"] - 1
        and result["cell_snapshot"].get("phase") == (0 if args.expect_retired else 1)
        and result["cell_snapshot"].get("mode") == 1
        and result["cell_snapshot"].get("reserved_rounds") == 1
        and result["cell_snapshot"].get("issued_round") == 0
        and result["cell_snapshot"].get("valid_tokens") == 0
        and result["cell_snapshot"].get("error") == 0
        and not result["details"]["cleanup_errors"]
        and result["first_rejection"] is None
    )

    if passed:
        result["pass"] = True
        result["overall"] = "PASS"
        result["first_rejection"] = None
    elif result["first_rejection"] is None:
        reject("one or more validation checks failed")

    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
