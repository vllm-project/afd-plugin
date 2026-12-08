# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The GPU disaggregation launcher places the 2P1A1F processes and stops them
in order.

Dry runs (``AFD_DRY_RUN=1``) of the real recipes check where each process runs
and what it gets. The stop runs with ``kill`` and ``curl`` recorded.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from tests.unit.fakes.recipe import REQUEST_SHAPING, commands

RECIPES = Path(__file__).resolve().parents[3] / "recipe" / "gpu"
STAGE = "deepseek_v2_lite/prefill_decode_disaggregation"
M2N_RECIPES = sorted((RECIPES / "DeepEPM2NAFDConnector" / STAGE).glob("*.sh"))
P2P_RECIPES = sorted((RECIPES / "P2pNcclAFDConnector" / STAGE).glob("*.sh"))
M2N_GRAPH = RECIPES / "DeepEPM2NAFDConnector" / STAGE / "2p1a1f_graph_dbo.sh"
P2P_GRAPH = RECIPES / "P2pNcclAFDConnector" / STAGE / "2p1a1f_graph_dbo.sh"
# The launcher's stop with kill and curl recorded on fd 3. A process exits on
# its first SIGTERM, or when first waited for (kill -0 PID), as the FFN service
# does; the group probes (kill -0 -- -PID) then find nothing.
STOP = r"""
source "$0"
exec 3>&1
declare -A gone
kill() {
    if [[ $2 != -- && ! ${gone[$2]} ]]; then
        if [[ $1 == -TERM ]]; then echo "TERM $2" >&3; else echo "WAIT $2" >&3; fi
        gone[$2]=1
    fi
    [[ $1 != -0 ]]
}
curl() { echo "POST ${*: -1}" >&3; }
FFN_LAUNCH=$1 FFN_PORT=18304 ATTN_PID=attention FFN_PID=ffn
PREFILL_PIDS=(prefill0 prefill1) PROXY_PID=proxy
afd_disaggregation_stop
"""

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def recipe_id(recipe: Path) -> str:
    return f"{recipe.parents[2].name}/{recipe.stem}"


@pytest.mark.parametrize("recipe", M2N_RECIPES + P2P_RECIPES, ids=recipe_id)
def test_recipes_place_two_prefill_servers_a_decode_pair_and_the_proxy(
    recipe: Path,
) -> None:
    pod = commands(recipe)
    ffn, attention = pod["ffn.log"], pod["attn.log"]

    assert len(pod) == 5
    for i in (0, 1):
        assert pod[f"afd_prefill{i}.log"].startswith(
            f"CUDA_VISIBLE_DEVICES={i} VLLM_NIXL_SIDE_CHANNEL_PORT={5601 + i} "
            "VLLM_ENABLE_V1_MULTIPROCESSING=1 vllm serve /models/m "
            f"--host 127.0.0.1 --port {18301 + i} "
        )
        assert "kv_producer" in pod[f"afd_prefill{i}.log"]
    assert attention.startswith(
        "CUDA_VISIBLE_DEVICES=2 VLLM_NIXL_SIDE_CHANNEL_PORT=5603 "
    )
    assert "--port 18303 " in attention and "kv_consumer" in attention
    # The FFN pairs with Attention over AFD and takes no part in the KV transfer.
    assert ffn.startswith("CUDA_VISIBLE_DEVICES=3 ") and "kv-transfer" not in ffn
    assert pod["proxy.log"].endswith(
        "--port 18305 --prefiller-hosts 127.0.0.1 127.0.0.1 --prefiller-ports "
        "18301 18302 --decoder-hosts 127.0.0.1 --decoder-ports 18303 "
    )
    for flag in ("--enforce-eager", "FULL_DECODE_ONLY", "--enable-dbo", '"port": 6269'):
        assert (flag in ffn) == (flag in attention)


@pytest.mark.parametrize("recipe", M2N_RECIPES, ids=recipe_id)
def test_m2n_recipes_start_the_ffn_service_without_request_shaping(
    recipe: Path,
) -> None:
    pod = commands(recipe)

    assert pod["ffn.log"].startswith(
        "CUDA_VISIBLE_DEVICES=3 torchrun --nproc-per-node=1 --nnodes=1 "
        "--node-rank=0 --master-addr=127.0.0.1 --master-port=6270 "
        "-m afd_plugin.ffn_faas serve /models/m --backend gpu-deepep-m2n "
    )
    assert pod["ffn.log"].endswith("--status-port 18304 ")
    assert not [flag for flag in REQUEST_SHAPING if flag in pod["ffn.log"]]
    # Attention's workers get time to release the DeepEP lanes with the FFN.
    assert "--shutdown-timeout 10 " in pod["attn.log"]


@pytest.mark.parametrize(
    ("recipe", "env"),
    [(M2N_GRAPH, {"FFN_LAUNCH": "worker"}), (P2P_GRAPH, {})],
    ids=["m2n-worker", "p2p"],
)
def test_worker_launch_starts_the_ffn_as_vllm_serve(
    recipe: Path, env: dict[str, str]
) -> None:
    pod = commands(recipe, **env)

    assert pod["ffn.log"].startswith("CUDA_VISIBLE_DEVICES=3 vllm serve /models/m ")
    assert pod["ffn.log"].endswith("--port 18304 ")
    assert "--shutdown-timeout" not in pod["attn.log"]


def test_num_prefill_moves_the_decode_pair_and_the_proxy() -> None:
    pod = commands(M2N_GRAPH, NUM_PREFILL="3")

    assert pod["attn.log"].startswith(
        "CUDA_VISIBLE_DEVICES=3 VLLM_NIXL_SIDE_CHANNEL_PORT=5604 "
    )
    assert pod["ffn.log"].startswith("CUDA_VISIBLE_DEVICES=4 ")
    assert pod["proxy.log"].endswith(
        "--port 18306 --prefiller-hosts 127.0.0.1 127.0.0.1 127.0.0.1 "
        "--prefiller-ports 18301 18302 18303 --decoder-hosts 127.0.0.1 "
        "--decoder-ports 18304 "
    )


@pytest.mark.parametrize(
    ("launch", "decode"),
    [
        # /stop the service, stop Attention, then wait for the service to exit.
        ("faas", ["POST http://127.0.0.1:18304/stop", "TERM attention", "WAIT ffn"]),
        ("worker", ["TERM attention", "TERM ffn"]),
    ],
)
def test_stop_order_is_decode_pair_prefill_then_proxy(
    launch: str, decode: list[str]
) -> None:
    launcher = RECIPES / "common" / "afd_disaggregation.sh"
    stop = subprocess.run(
        ["bash", "-c", STOP, str(launcher), launch], capture_output=True, text=True
    )

    assert stop.stdout.splitlines() == [
        *decode,
        "TERM prefill0",
        "TERM prefill1",
        "TERM proxy",
    ]
