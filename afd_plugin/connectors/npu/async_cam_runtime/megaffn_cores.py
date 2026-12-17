"""Resolve Async CAM transport width and the local MegaFFN block budget."""

from __future__ import annotations

import ctypes
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# acl_rt.h: aclrtGetDeviceInfo attributes and aclrtDevResLimitType.
_ACL_DEV_ATTR_AICPU_CORE_NUM = 1
_ACL_DEV_ATTR_CUBE_CORE_NUM = 102
_ACL_DEV_ATTR_VECTOR_CORE_NUM = 201
_ACL_RT_DEV_RES_CUBE_CORE = 0
_ACL_RT_DEV_RES_VECTOR_CORE = 1

DEFAULT_COMMUNICATION_AIVS = 8
_MAX_AFD_AIVS = 64  # AFDBuffer wire limit (afd.hpp)


@dataclass(frozen=True)
class MegaFFNCoreConfig:
    """The optional manual AIC budget includes all service overhead."""

    mode: str = "auto"
    communication_aiv_num: int = DEFAULT_COMMUNICATION_AIVS
    aic_num: int | None = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> MegaFFNCoreConfig:
        if not isinstance(raw, Mapping) or set(raw) - {
            "mode",
            "communication_aiv_num",
            "aic_num",
        }:
            raise ValueError("Invalid megaffn_core_config fields")
        mode = raw.get("mode", "auto")
        width = raw.get("communication_aiv_num", DEFAULT_COMMUNICATION_AIVS)
        if type(width) is not int or not 0 < width <= _MAX_AFD_AIVS or width % 2:
            raise ValueError(
                "communication_aiv_num must be a positive even integer <= 64"
            )
        budget = raw.get("aic_num")
        if mode == "manual":
            if type(budget) is not int or budget <= 0:
                raise ValueError("manual mode requires a positive integer aic_num")
        elif mode != "auto" or "aic_num" in raw:
            raise ValueError("Use mode auto without aic_num or manual with aic_num")
        return cls(mode, width, budget)

    def to_mapping(self) -> dict[str, Any]:
        result = dict(mode=self.mode, communication_aiv_num=self.communication_aiv_num)
        if self.aic_num is not None:
            result["aic_num"] = self.aic_num
        return result


@dataclass(frozen=True)
class DeviceCores:
    aic: int
    aiv: int
    aicpu: int

    @classmethod
    def query(cls, device: int) -> DeviceCores:
        """Intersect SoC counts with the CANN device, thread and stream limits."""
        import torch

        acl = ctypes.CDLL("libascendcl.so")
        stream = ctypes.c_void_p(torch.npu.current_stream(device).npu_stream)

        def read(name: str, *args: Any) -> int:
            value = (
                ctypes.c_int64() if name == "aclrtGetDeviceInfo" else ctypes.c_uint32()
            )
            rc = getattr(acl, name)(*args, ctypes.byref(value))
            if rc or value.value <= 0:
                raise RuntimeError(
                    f"{name} failed on npu:{device} rc={rc} value={value.value}"
                )
            return value.value

        def available(attr: int, kind: int) -> int:
            return min(
                read("aclrtGetDeviceInfo", device, attr),
                read("aclrtGetDeviceResLimit", device, kind),
                read("aclrtGetResInCurrentThread", kind),
                read("aclrtGetStreamResLimit", stream, kind),
            )

        return cls(
            available(_ACL_DEV_ATTR_CUBE_CORE_NUM, _ACL_RT_DEV_RES_CUBE_CORE),
            available(_ACL_DEV_ATTR_VECTOR_CORE_NUM, _ACL_RT_DEV_RES_VECTOR_CORE),
            read("aclrtGetDeviceInfo", device, _ACL_DEV_ATTR_AICPU_CORE_NUM),
        )
