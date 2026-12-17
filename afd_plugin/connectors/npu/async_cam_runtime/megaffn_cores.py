"""Async CAM configuration and attention-side communication admission."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# acl_rt.h: the attention sender and receiver only consume Vector cores.
_ACL_DEV_ATTR_VECTOR_CORE_NUM = 201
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


def attention_aiv_limit(device: int) -> int:
    """Conservative co-residency limit for DispatchSend and CombineRecv."""
    import acl
    import torch

    def checked(name: str, result: tuple[int, int]) -> int:
        value, rc = result
        if rc or value <= 0:
            raise RuntimeError(f"{name} failed on npu:{device} rc={rc} value={value}")
        return value

    rt = acl.rt
    vector = _ACL_RT_DEV_RES_VECTOR_CORE
    stream = torch.npu.current_stream(device).npu_stream
    return min(
        checked(
            "get_device_info", rt.get_device_info(device, _ACL_DEV_ATTR_VECTOR_CORE_NUM)
        ),
        checked("get_device_res_limit", rt.get_device_res_limit(device, vector)),
        checked("get_res_in_current_thread", rt.get_res_in_current_thread(vector)),
        checked("get_stream_res_limit", rt.get_stream_res_limit(stream, vector)),
    )
