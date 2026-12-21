# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU tests for DeepEP M2N topology discovery and network planning."""

from __future__ import annotations

import ctypes
import os
import struct

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.third_party import pynvml  # noqa: E402

from afd_plugin.connectors.gpu.deepep_m2n.network import (  # noqa: E402
    NetworkConfig,
    RankTopology,
    apply_gin_environment,
    nvlink_domain_id,
    plan_network,
)


def _rank(rank: int, host: str, domain: str | None = None) -> RankTopology:
    return RankTopology(
        world_rank=rank, host=host, nvlink_domain=domain or f"host:{host}"
    )


def _two_hosts() -> list[RankTopology]:
    return [_rank(r, f"n{r // 2}") for r in range(4)]


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"gin": "maybe"}, "network.gin"),
        ({"hybrid": "maybe"}, "network.hybrid"),
        ({"rdma_traffic_class": -1}, "rdma_traffic_class"),
        # NICs are NCCL's own choice; the connector plans none.
        ({"bogus": 1}, "unknown network options"),
    ],
)
def test_network_config_rejects_invalid_values(raw, message):
    """Bad ``gin``/``hybrid``/traffic class and unknown keys are rejected.

    Why: bad or removed network settings must fail at parse time.
    """
    with pytest.raises(ValueError, match=message):
        NetworkConfig.from_mapping(raw)


def test_single_host_needs_no_rdma():
    """Four ranks on one host: one domain, GIN off.

    Why: single-node runs must never touch RDMA.
    """
    plan = plan_network([_rank(r, "n0") for r in range(4)], NetworkConfig())

    assert (plan.num_domains, plan.ranks_per_domain, plan.use_gin) == (1, 4, False)


def test_ranks_on_several_hosts_use_gin():
    """Two hosts of two ranks: two domains, GIN on.

    Why: GIN (RDMA) is DeepEP's only path between NVLink domains.
    """
    plan = plan_network(_two_hosts(), NetworkConfig())

    assert (plan.num_domains, plan.ranks_per_domain, plan.use_gin) == (2, 2, True)


def test_nvl72_is_one_domain_even_with_uneven_hosts():
    # One NVLink fabric spans the hosts, so per-host counts need not match.
    """Four ranks on two trays (3+1) in one NVLink fabric: one domain of 4,
    GIN off.

    Why: NVL72 is one domain; per-host layout rules must not apply.
    """
    ranks = [_rank(r, f"tray{0 if r < 3 else 1}", domain="nvl:abc:1") for r in range(4)]

    plan = plan_network(ranks, NetworkConfig())

    assert (plan.num_domains, plan.ranks_per_domain, plan.use_gin) == (1, 4, False)


def test_gin_off_across_nvlink_domains_is_an_error():
    # NVLink load/store cannot reach another domain; GIN is the only path.
    """``gin: off`` with ranks on two hosts raises.

    Why: without GIN DeepEP cannot reach another NVLink domain.
    """
    with pytest.raises(RuntimeError, match="span 2 NVLink domains"):
        plan_network(_two_hosts(), NetworkConfig(gin="off"))


@pytest.mark.parametrize(("gin", "use_gin"), [("off", False), ("on", True)])
def test_forced_gin_on_one_host_is_honored(gin, use_gin):
    """``gin: off``/``on`` with all ranks on one host plans as forced.

    Why: the multi-domain check must not block single-node use.
    """
    plan = plan_network([_rank(r, "n0") for r in range(2)], NetworkConfig(gin=gin))

    assert plan.use_gin is use_gin


def test_gin_environment_follows_the_plan(monkeypatch):
    """``EP_DISABLE_GIN`` is 1 without GIN and absent with it.

    Why: DeepEP reads it when the connector creates its buffers.
    """
    monkeypatch.delenv("EP_DISABLE_GIN", raising=False)

    apply_gin_environment(plan_network([_rank(0, "n0")], NetworkConfig()))
    assert os.environ["EP_DISABLE_GIN"] == "1"

    apply_gin_environment(plan_network(_two_hosts(), NetworkConfig()))
    assert "EP_DISABLE_GIN" not in os.environ


_CLUSTER = bytes.fromhex("cd490bd7b71d464ca344f8dd11e69dde")
_CLIQUE = 3143


def _fake_fabric(monkeypatch, *, state, status, versioned=True):
    """Patch vLLM's pynvml so each fabric query writes NVML's C struct bytes.

    The bytes follow nvml.h, not vLLM's ctypes classes, so a class whose
    layout differs from NVML's reads the wrong fields.
    """

    def write(ref, raw):
        ctypes.memmove(ctypes.addressof(ref._obj), raw, len(raw))

    def legacy_query(handle, ref):
        # nvmlGpuFabricInfo_t: clusterUuid[16], status, cliqueId, state.
        write(ref, struct.pack("<16siII", _CLUSTER, status, _CLIQUE, state))

    def versioned_query(handle, ref):
        if not versioned:
            raise pynvml.NVMLError(pynvml.NVML_ERROR_FUNCTION_NOT_FOUND)
        # nvmlGpuFabricInfo_v2_t: version, clusterUuid[16], status, cliqueId,
        # state, healthMask.
        raw = struct.pack(
            "<I16siIII",
            pynvml.nvmlGpuFabricInfo_v2,
            _CLUSTER,
            status,
            _CLIQUE,
            state,
            0,
        )
        write(ref, raw)

    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByPciBusId", lambda pci: pci)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetGpuFabricInfo", legacy_query)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetGpuFabricInfoV", versioned_query)


def test_nvl72_domain_is_the_fabric_clique(monkeypatch):
    """A completed NVLink fabric names its NVL72 clique.

    Why: vLLM's vendored c_nvmlGpuFabricInfo_t declares clusterUuid as 80
    bytes where NVML's has 16, so the legacy query read state 0 on GB200 and
    split one NVL72 clique into per-host domains; the transport then rejected
    the domain count. The versioned query's struct matches NVML's.
    """
    _fake_fabric(
        monkeypatch,
        state=pynvml.NVML_GPU_FABRIC_STATE_COMPLETED,
        status=pynvml.NVML_SUCCESS,
    )

    assert nvlink_domain_id("0008:01:00.0") == f"nvl:{_CLUSTER.hex()}:{_CLIQUE}"


@pytest.mark.parametrize(
    ("state", "status", "versioned"),
    [
        pytest.param(
            pynvml.NVML_GPU_FABRIC_STATE_IN_PROGRESS,
            pynvml.NVML_SUCCESS,
            True,
            id="fabric-not-completed",
        ),
        pytest.param(
            pynvml.NVML_GPU_FABRIC_STATE_COMPLETED,
            pynvml.NVML_ERROR_UNKNOWN,
            True,
            id="fabric-probe-failed",
        ),
        pytest.param(
            pynvml.NVML_GPU_FABRIC_STATE_COMPLETED,
            pynvml.NVML_SUCCESS,
            False,
            id="driver-without-versioned-query",
        ),
    ],
)
def test_unusable_fabric_info_is_one_domain_per_host(
    monkeypatch, state, status, versioned
):
    """Fabric info that names no usable clique gives no domain id, so the
    caller falls back to one domain per host."""
    _fake_fabric(monkeypatch, state=state, status=status, versioned=versioned)

    assert nvlink_domain_id("0008:01:00.0") is None
