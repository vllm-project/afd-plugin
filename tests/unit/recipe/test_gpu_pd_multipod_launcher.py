# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The multi-pod prefill/decode launcher starts one role per pod.

Dry runs (``AFD_DRY_RUN=1``) of the GLM-5.3 FP8 recipes check what
``pd_multipod.sh`` decides: how a native instance splits data parallelism
across its pods, which role produces and which consumes KV, which ``LAYOUT``
entry an AFD pod runs, what the proxy lists, and which pods it refuses. The
recipes' vLLM settings are not checked here, except that the prefill and
decode token budgets stay separate, and that DeepSeek-V4.1-Flash's two sides
agree on their KV caches and keep the 2A4F recipe's decode. Real runs (fake
servers) check that an AFD pod stops its servers on SIGTERM and fails when one
of them does.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

from tests.unit.fakes.recipe import RUN_SETTINGS, commands, run

RECIPES = Path(__file__).resolve().parents[3] / "recipe" / "gpu"
STAGE = "glm_5_3/prefill_decode_disaggregation"
NATIVE = RECIPES / "baseline" / STAGE / "multipod_pd_fp8.sh"
AFD = RECIPES / "DeepEPM2NAFDConnector" / STAGE / "multipod_pd_afd_fp8.sh"
NATIVE_MTP = RECIPES / "baseline" / STAGE / "multipod_pd_mtp_fp8.sh"
AFD_MTP = RECIPES / "DeepEPM2NAFDConnector" / STAGE / "multipod_pd_afd_mtp_fp8.sh"
AFD_2P = RECIPES / "DeepEPM2NAFDConnector" / STAGE / "multipod_2p_afd_mtp_fp8.sh"
V41 = RECIPES / "DeepEPM2NAFDConnector" / "deepseek_v41_flash"
V41_PD = V41 / "prefill_decode_disaggregation" / "multipod_8p2a4f_graph.sh"
V41_2A4F = V41 / "prefill_decode_colocation" / "2a4f_graph_dp2tp1.sh"

POD = {"LEADER_HOST": "lead", "NIXL_HOST": "10.0.0.5"}
AFD_POD = {"NIXL_HOST": "10.0.0.5", "FFN_HEAD_HOST": "ffn0", "ATTN_HEAD_HOST": "attn0"}

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _kv_role(role: str) -> str:
    # The dry run prints the JSON shell-quoted (printf %q).
    return f'\\"kv_role\\":\\ \\"{role}\\"'


@pytest.mark.parametrize(
    ("shape", "pod", "expected", "absent"),
    [
        (
            {},
            "0",
            (
                "--data-parallel-size 8 --data-parallel-size-local 4 "
                "--data-parallel-address lead --data-parallel-rpc-port 13365 "
            ),
            "--headless",
        ),
        ({}, "1", "--headless --data-parallel-start-rank 4 ", None),
        (
            {"GPUS_PER_POD": "8", "PODS_PER_INSTANCE": "4"},
            "3",
            "--data-parallel-size 32 --data-parallel-size-local 8 "
            "--data-parallel-address lead --data-parallel-rpc-port 13365 "
            "--headless --data-parallel-start-rank 24 ",
            None,
        ),
    ],
)
def test_native_instance_pods_split_data_parallelism(
    shape: dict[str, str], pod: str, expected: str, absent: str | None
) -> None:
    command = commands(NATIVE, ROLE="prefill", POD_INDEX=pod, **shape, **POD)[
        "prefill.log"
    ]

    assert expected in command
    assert absent is None or absent not in command


def test_one_pod_instance_runs_without_a_leader() -> None:
    """``PODS_PER_INSTANCE=1``: one engine on the pod's GPUs, no headless peers."""
    command = commands(
        NATIVE,
        ROLE="decode",
        GPUS_PER_POD="8",
        PODS_PER_INSTANCE="1",
        NIXL_HOST="10.0.0.5",
    )["decode.log"]

    assert "--tensor-parallel-size 1 --data-parallel-size 8 " in command
    assert "--data-parallel-address" not in command
    assert "--headless" not in command


@pytest.mark.parametrize(
    ("role", "port", "kv_role"),
    [("prefill", "18301", "kv_producer"), ("decode", "18303", "kv_consumer")],
)
def test_native_roles_move_kv_from_prefill_to_decode(
    role: str, port: str, kv_role: str
) -> None:
    command = commands(NATIVE, ROLE=role, **POD)[f"{role}.log"]

    assert _kv_role(kv_role) in command
    assert f"--port {port} " in command
    assert "VLLM_NIXL_SIDE_CHANNEL_HOST=10.0.0.5 " in command
    assert "--served-model-name glm-5.3 " in command


@pytest.mark.parametrize(
    ("native", "afd"),
    [(NATIVE, AFD), (NATIVE_MTP, AFD_MTP), (NATIVE_MTP, AFD_2P)],
    ids=["pd", "mtp", "2p-mtp"],
)
def test_afd_recipes_run_the_native_prefill(native: Path, afd: Path) -> None:
    env = {"ROLE": "prefill", "POD_INDEX": "1", **POD}

    assert commands(native, **env) == commands(afd, **env)


def test_decode_token_budget_is_separate_from_the_prefill() -> None:
    env = {
        "MAX_NUM_BATCHED_TOKENS_PREFILL": "16384",
        "MAX_NUM_BATCHED_TOKENS_DECODE": "2048",
    }
    prefill = commands(NATIVE, ROLE="prefill", **POD, **env)["prefill.log"]
    decode = commands(NATIVE, ROLE="decode", **POD, **env)["decode.log"]
    attention = commands(AFD, ROLE="afd", POD_INDEX="2", DBO="1", **AFD_POD, **env)[
        "attn.log"
    ]

    assert "--max-num-batched-tokens 16384 " in prefill
    assert "--max-num-batched-tokens 2048 " in decode
    assert "--max-num-batched-tokens 2048 " in attention
    # DBO must never split a prefill step.
    assert "--dbo-prefill-token-threshold 2049 " in attention


def test_afd_pods_run_their_layout_entry_and_attention_takes_the_kv() -> None:
    # Default LAYOUT 0A4F,0A4F,4A0F,4A0F: FFN pods first.
    ffn = commands(AFD, ROLE="afd", POD_INDEX="0", **AFD_POD)
    attention = commands(AFD, ROLE="afd", POD_INDEX="2", **AFD_POD)

    assert list(ffn) == ["ffn.log"]
    assert list(attention) == ["attn.log"]
    assert '\\"kv_role\\":\\"kv_consumer\\"' in attention["attn.log"]
    assert "--served-model-name glm-5.3 " in attention["attn.log"]
    assert "--port 18000" in attention["attn.log"]
    assert "--kv-transfer-config" not in ffn["ffn.log"]
    assert "--served-model-name" not in ffn["ffn.log"]


def test_v41_prefill_and_attention_agree_on_their_kv_caches() -> None:
    nixl = {"NIXL_HOST": "10.0.0.5"}
    prefill = commands(V41_PD, ROLE="prefill", **nixl)["prefill.log"]
    attention = commands(V41_PD, ROLE="afd", **nixl)["attn.log"]

    assert "--tensor-parallel-size 1 --data-parallel-size 8 " in prefill
    assert _kv_role("kv_producer") in prefill
    assert '\\"kv_role\\":\\"kv_consumer\\"' in attention
    for flag in (
        "serve /models/m ",
        "--no-swa-bounded-replay ",
        "--language-model-only ",
        "--max-model-len 262144 ",
        "--tensor-parallel-size 1 ",
    ):
        assert flag in prefill
        assert flag in attention
    for command in (prefill, attention):
        assert "--no-enable-prefix-caching" not in command


def test_v41_decode_is_the_2a4f_recipe() -> None:
    decode = commands(V41_PD, ROLE="afd", NIXL_HOST="10.0.0.5")
    recipe = commands(V41_2A4F, POD="AFD_0", SERVE_HOST="0.0.0.0")

    # Only the context length, prefix caching, the FFN's experts kernel (left to
    # vLLM) and the P/D flags differ.
    def shared(command: str) -> str:
        for flag in ("--no-enable-prefix-caching ", "--moe-backend marlin "):
            command = command.replace(flag, "")
        return command.replace("--max-model-len 4096 ", "--max-model-len 262144 ")

    assert decode["ffn.log"] == shared(recipe["ffn.log"])
    attention, _, pd_flags = decode["attn.log"].partition("--served-model-name ")
    assert attention + "--port 18000 " == shared(recipe["attn.log"])
    assert pd_flags.startswith("deepseek-v4.1-flash --kv-transfer-config ")


@pytest.mark.parametrize(
    ("layout", "pod"),
    [("0A4F,4A0F", "0"), ("0A4F,4A0F", "1"), ("4A4F", "0")],
    ids=["ffn", "attention", "both"],
)
def test_afd_decode_fails_when_a_server_fails(
    tmp_path: Path, layout: str, pod: str
) -> None:
    # A launcher that exits with 0, or keeps a peer running, hides the failure
    # from the pod's restart policy while the other pods wait.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # The FFN fails; a peer in the same pod would run on.
    attention = "exec sleep 300" if layout == "4A4F" else "exit 7"
    for name, body in (("torchrun", "exit 7"), ("vllm", attention)):
        fake = bin_dir / name
        fake.write_text(f"#!/bin/sh\n{body}\n")
        fake.chmod(0o755)
    env = {key: value for key, value in os.environ.items() if key not in RUN_SETTINGS}
    env.pop("AFD_DRY_RUN", None)
    env.update(
        PATH=f"{bin_dir}{os.pathsep}{env.get('PATH', '')}",
        MODEL_PATH="/models/m",
        ROLE="afd",
        LAYOUT=layout,
        POD_INDEX=pod,
        **AFD_POD,
    )

    result = subprocess.run(
        ["bash", str(AFD)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 7
    assert "failed with status 7" in result.stderr


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("pod", ["0", "2"], ids=["ffn", "attention"])
def test_afd_decode_stops_its_servers_on_sigterm(tmp_path: Path, pod: str) -> None:
    # A pod restart sends SIGTERM to the launcher only; servers it leaves
    # running keep the GPUs and the KV peers' NIXL buffers.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pids = tmp_path / "pids"
    for name in ("vllm", "torchrun"):
        fake = bin_dir / name
        fake.write_text('#!/bin/sh\necho $$ >> "$FAKE_PIDS"\nexec sleep 300\n')
        fake.chmod(0o755)
    env = {key: value for key, value in os.environ.items() if key not in RUN_SETTINGS}
    env.pop("AFD_DRY_RUN", None)
    env.update(
        PATH=f"{bin_dir}{os.pathsep}{env.get('PATH', '')}",
        FAKE_PIDS=str(pids),
        MODEL_PATH="/models/m",
        ROLE="afd",
        POD_INDEX=pod,
        **AFD_POD,
    )
    launcher = subprocess.Popen(
        ["bash", str(AFD)],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 30
        while not (pids.exists() and pids.read_text().split()):
            assert launcher.poll() is None, launcher.communicate()[1]
            assert time.monotonic() < deadline, "the server never started"
            time.sleep(0.05)
        servers = [int(pid) for pid in pids.read_text().split()]

        launcher.send_signal(signal.SIGTERM)
        launcher.wait(timeout=10)

        deadline = time.monotonic() + 5
        while any(_alive(pid) for pid in servers) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not [pid for pid in servers if _alive(pid)]
    finally:
        launcher.kill()
        for pid in pids.read_text().split() if pids.exists() else ():
            if _alive(int(pid)):
                os.kill(int(pid), signal.SIGKILL)


@pytest.mark.parametrize(
    ("recipe", "decoders", "ports"),
    [
        (NATIVE, "d0 d1", "--decoder-ports 18303 18303"),
        (AFD, "attn0", "--decoder-ports 18000"),
        (NATIVE, "d0 d1:9000", "--decoder-ports 18303 9000"),
    ],
)
def test_proxy_lists_every_instance_leader(
    recipe: Path, decoders: str, ports: str
) -> None:
    command = commands(
        recipe, ROLE="proxy", PREFILL_HOSTS="p0 p1", DECODE_HOSTS=decoders
    )["proxy.log"]

    assert "--prefiller-hosts p0 p1 --prefiller-ports 18301 18301 " in command
    assert f"--decoder-hosts {decoders.replace(':9000', '')} {ports}" in command
    assert "--port 18305 " in command


def test_proxy_rejects_a_wrong_prefill_instance_count() -> None:
    result = run(AFD_2P, ROLE="proxy", PREFILL_HOSTS="p0", DECODE_HOSTS="attn0")

    assert result.returncode != 0
    assert "PREFILL_HOSTS must list the 2 prefill instance leaders" in result.stderr


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"ROLE": "afd", **POD}, "ROLE must be one of: prefill decode proxy"),
        ({"ROLE": "decode", "NIXL_HOST": "10.0.0.5"}, "needs LEADER_HOST"),
        (
            {"ROLE": "decode", "LEADER_HOST": "lead", "NIXL_HOST": "127.0.0.1"},
            "cannot reach it",
        ),
        ({"ROLE": "prefill", "POD_INDEX": "2", **POD}, "outside an instance of 2 pods"),
    ],
)
def test_launcher_rejects_a_pod_it_cannot_place(
    env: dict[str, str], message: str
) -> None:
    result = run(NATIVE, **env)

    assert result.returncode != 0
    assert message in result.stderr
