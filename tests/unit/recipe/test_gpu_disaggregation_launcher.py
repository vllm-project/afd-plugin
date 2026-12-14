# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The GPU disaggregation launcher places the 2P1A1F processes and stops them
in order.

Dry runs (``AFD_DRY_RUN=1``) of the real recipes check where each process runs
and what it gets. The stop order runs with ``kill`` and ``curl`` recorded; runs
with stand-in executables check that no started process outlives the script.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit.fakes.recipe import REQUEST_SHAPING, commands, run

RECIPES = Path(__file__).resolve().parents[3] / "recipe" / "gpu"
LAUNCHER = RECIPES / "common" / "afd_disaggregation.sh"
STAGE = "deepseek_v2_lite/prefill_decode_disaggregation"
M2N_RECIPES = sorted((RECIPES / "DeepEPM2NAFDConnector" / STAGE).glob("*.sh"))
P2P_RECIPES = sorted((RECIPES / "P2pNcclAFDConnector" / STAGE).glob("*.sh"))
M2N_GRAPH = RECIPES / "DeepEPM2NAFDConnector" / STAGE / "2p1a1f_graph_dbo.sh"
P2P_GRAPH = RECIPES / "P2pNcclAFDConnector" / STAGE / "2p1a1f_graph_dbo.sh"
# The launcher's stop for the roles that started ($2), with kill and curl
# recorded on fd 3. A process exits on its first SIGTERM, or when first waited
# for (kill -0 PID), as the FFN service does.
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
FFN_LAUNCH=$1 FFN_PORT=18304 ATTN_PID= FFN_PID= PROXY_PID= PREFILL_PIDS=()
for role in $2; do
    case $role in
        prefill*) PREFILL_PIDS+=("$role") ;;
        *) printf -v "${role^^}_PID" %s "$role" ;;
    esac
done
afd_disaggregation_stop
"""
STARTED = "attn ffn prefill0 prefill1 proxy"
# Stand-in for vllm, torchrun, python3 (the proxy) and curl, run by this
# interpreter: it runs until SIGTERM, unless STAND_IN_MODE says otherwise.
STAND_IN = """#!{python}
import os
import signal
import sys

name, mode = os.path.basename(sys.argv[0]), os.environ["STAND_IN_MODE"].split()
if name == "curl":
    sys.exit(0)
if name == "python3" and "proxy-fails" in mode:
    sys.exit(3)
if name == "torchrun" and "ffn-ignores-sigterm" in mode:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if name == "vllm" and "18301" in sys.argv and "interrupt" in mode:
    os.kill(os.getppid(), signal.SIGTERM)
while True:
    signal.pause()
"""

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
needs_setsid = pytest.mark.skipif(
    shutil.which("setsid") is None, reason="needs setsid (util-linux)"
)


def recipe_id(recipe: Path) -> str:
    return f"{recipe.parents[2].name}/{recipe.stem}"


def survivors(stand_ins: Path) -> list[int]:
    """Live processes started with this run's environment."""
    marker = f"STAND_INS={stand_ins}\0".encode()
    pids = []
    for environ in Path("/proc").glob("[0-9]*/environ"):
        with contextlib.suppress(OSError):
            if marker in environ.read_bytes():
                pids.append(int(environ.parent.name))
    return pids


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


@pytest.mark.parametrize("value", ["0", "-1", "two"])
def test_num_prefill_must_be_a_positive_whole_number(value: str) -> None:
    result = run(M2N_GRAPH, NUM_PREFILL=value)

    assert result.returncode == 1
    assert "NUM_PREFILL must be a positive whole number" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize(
    ("launch", "started", "signals"),
    [
        # /stop the service, stop Attention, then wait for the service to exit.
        (
            "faas",
            STARTED,
            ["POST http://127.0.0.1:18304/stop", "TERM attn", "WAIT ffn"]
            + ["TERM prefill0", "TERM prefill1", "TERM proxy"],
        ),
        (
            "worker",
            STARTED,
            ["TERM attn", "TERM ffn", "TERM prefill0", "TERM prefill1", "TERM proxy"],
        ),
        # Stopped while starting, after the prefill servers: only they stop.
        ("faas", "prefill0 prefill1", ["TERM prefill0", "TERM prefill1"]),
    ],
    ids=["service", "worker", "partial-start"],
)
def test_stop_order_covers_the_started_processes(
    launch: str, started: str, signals: list[str]
) -> None:
    stop = subprocess.run(
        ["bash", "-c", STOP, str(LAUNCHER), launch, started],
        capture_output=True,
        text=True,
    )

    assert stop.stdout.splitlines() == signals


@needs_setsid
@pytest.mark.parametrize(
    ("mode", "returncode", "sigkill"),
    [
        # The proxy fails to start: the script stops the others, exiting as it did.
        ("proxy-fails", 3, False),
        # SIGTERM reaches the script while it starts the processes.
        ("interrupt", -signal.SIGTERM, False),
        # The FFN ignores SIGTERM: it gets SIGKILL, and the script reports it.
        ("proxy-fails ffn-ignores-sigterm", 1, True),
    ],
    ids=["failed-start", "interrupted-start", "forced-kill"],
)
def test_no_started_process_outlives_the_script(
    tmp_path: Path, mode: str, returncode: int, sigkill: bool
) -> None:
    (tmp_path / "bin").mkdir()
    for name in ("vllm", "torchrun", "python3", "curl"):
        (tmp_path / "bin" / name).write_text(STAND_IN.format(python=sys.executable))
        (tmp_path / "bin" / name).chmod(0o755)
    env = {
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "STAND_INS": str(tmp_path),
        "STAND_IN_MODE": mode,
        "STOP_TIMEOUT_S": "1",
        "MODEL_PATH": "/models/m",
    }
    try:
        result = subprocess.run(
            ["bash", str(M2N_GRAPH)],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

        assert result.returncode == returncode, result.stderr
        assert ("sent SIGKILL" in result.stderr) == sigkill
        assert not survivors(tmp_path)
    finally:
        for pid in survivors(tmp_path):
            os.kill(pid, signal.SIGKILL)
