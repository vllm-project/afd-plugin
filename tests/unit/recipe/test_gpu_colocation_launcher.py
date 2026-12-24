# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The GPU colocation launcher starts the FFN the way each recipe can run.

Dry runs (``AFD_DRY_RUN=1``) of the real recipes: the DeepEP M2N recipes start
the FFN on the standalone FFN service under ``torchrun``, the P2P recipes keep
``vllm serve``, and Attention always runs ``vllm serve``.
"""

from __future__ import annotations

import shlex
import shutil
from pathlib import Path

import pytest

from tests.e2e.models.glm_5_3 import cases as glm_cases
from tests.unit.fakes.recipe import REQUEST_SHAPING, commands, run

RECIPES = Path(__file__).resolve().parents[3] / "recipe" / "gpu"
STAGE = "prefill_decode_colocation"
M2N = RECIPES / "DeepEPM2NAFDConnector"
P2P = RECIPES / "P2pNcclAFDConnector"


def launcher_recipes(*patterns: str) -> list[Path]:
    """Recipes on the shared launcher; only they honor ``AFD_DRY_RUN``."""
    return sorted(
        recipe
        for pattern in patterns
        for recipe in RECIPES.glob(pattern)
        if "afd_colocation_serve" in recipe.read_text()
    )


M2N_RECIPES = launcher_recipes(f"DeepEPM2NAFDConnector/*/{STAGE}/*.sh")
GEMMA4_RECIPES = [r for r in M2N_RECIPES if r.parents[1].name == "gemma4_26b_a4b"]
DSV4_FLASH_RECIPES = launcher_recipes(
    f"DeepEPM2NAFDConnector/deepseek_v4_flash/{STAGE}/*.sh"
)
GLM_RECIPES = launcher_recipes(f"DeepEPM2NAFDConnector/glm_5_3/{STAGE}/*.sh")
# The two-Attention, two-FFN recipes; GLM-5.3's 4A4F ones have their own test.
M2N_2A2F_RECIPES = [r for r in M2N_RECIPES if r not in GLM_RECIPES]
P2P_RECIPES = launcher_recipes(f"P2pNcclAFDConnector/*/{STAGE}/*.sh")
QWEN3_GRAPH = M2N / "qwen3_30b_a3b" / STAGE / "2a2f_graph_dp2tp1.sh"
GLM_GRAPH = M2N / "glm_5_3" / STAGE / "4a4f_graph_dp4tp1.sh"
P2P_QWEN3 = P2P / "qwen3_30b_a3b" / STAGE / "2a2f_graph_dp2tp1.sh"
SERVICE = "-m afd_plugin.ffn_faas serve /models/m --backend gpu-deepep-m2n "
FFN_HEAD = "--master-addr=vllm-ffn-dp-service"
SERVICE_ERROR = "FFN_LAUNCH=faas (the FFN service) needs"
ATTENTION_STOP = "--shutdown-timeout 10 "

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def recipe_id(recipe: Path) -> str:
    return f"{recipe.parents[2].name}/{recipe.parents[1].name}/{recipe.stem}"


def test_recipe_sets_are_found() -> None:
    assert QWEN3_GRAPH in M2N_RECIPES and len(M2N_RECIPES) >= 13
    assert P2P_QWEN3 in P2P_RECIPES and len(P2P_RECIPES) >= 9
    assert len(GEMMA4_RECIPES) == 2
    assert len(DSV4_FLASH_RECIPES) == 2
    assert len(GLM_RECIPES) == 5


@pytest.mark.parametrize("recipe", M2N_2A2F_RECIPES, ids=recipe_id)
def test_m2n_recipes_start_the_ffn_service(recipe: Path) -> None:
    pod = commands(recipe)
    ffn, attention = pod["ffn.log"], pod["attn.log"]

    assert ffn.startswith(
        "CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc-per-node=2 --nnodes=1 "
        "--node-rank=0 --master-addr=127.0.0.1 --master-port=6240 " + SERVICE
    )
    assert "--tensor-parallel-size 1 --data-parallel-size 2 " in ffn
    assert ffn.endswith("--status-port 18001 ")
    assert "--host" not in ffn and "--port" not in ffn
    assert attention.startswith("CUDA_VISIBLE_DEVICES=2,3 vllm serve /models/m ")
    # Attention's workers get time to release the DeepEP lanes with the FFN.
    assert ATTENTION_STOP in attention
    # Both roles get the recipe's mode and DBO flags.
    for flag in ("--enforce-eager", "FULL_DECODE_ONLY", "--enable-dbo"):
        assert (flag in ffn) == (flag in attention)


@pytest.mark.parametrize("recipe", M2N_RECIPES, ids=recipe_id)
def test_ffn_service_gets_no_request_shaping(recipe: Path) -> None:
    """As in the E2E harness: Attention's control payloads drive every FFN step
    and graph capture, so the batch, length and capture budgets stay there."""
    pod = commands(recipe, VLLM_ARGS="--max-num-seqs 32 --max-model-len=2048")
    ffn, attention = pod["ffn.log"], pod["attn.log"]

    assert "--max-num-seqs 32 --max-model-len=2048 " in attention
    assert not [flag for flag in REQUEST_SHAPING if flag in ffn]
    assert ("--enable-ep-weight-filter" in ffn) == (
        "--enable-ep-weight-filter" in attention
    )


NCCL_RECIPE = M2N / "deepseek_v2_lite" / STAGE / "2a2f_graph_dp2tp1_nccl.sh"


def test_nccl_recipe_selects_the_nccl_transport_on_both_roles() -> None:
    """Purpose: the NCCL recipe should start the FFN on the standalone FFN
    service, as its E2E case does, and pass ``transport: nccl`` to both
    roles."""
    pod = commands(NCCL_RECIPE)

    assert SERVICE in pod["ffn.log"]
    for role in ("ffn.log", "attn.log"):
        assert '"connector_extra_config": {"transport": "nccl"}' in pod[role]


def test_nccl_recipe_still_takes_a_worker_launch() -> None:
    """Purpose: ``FFN_LAUNCH=worker`` should still override the NCCL
    recipe's service launch."""
    ffn = commands(NCCL_RECIPE, FFN_LAUNCH="worker")["ffn.log"]

    assert ffn.startswith("CUDA_VISIBLE_DEVICES=0,1 vllm serve /models/m ")
    assert '"connector_extra_config": {"transport": "nccl"}' in ffn


@pytest.mark.parametrize("recipe", GEMMA4_RECIPES, ids=recipe_id)
def test_gemma4_recipes_serve_the_text_model(recipe: Path) -> None:
    """The checkpoint names Gemma 4's multimodal class, so both roles, the FFN
    service included, take the text-model override. Attention runs Triton
    attention: vLLM 0.34's default FA4 corrupts Gemma 4's output on H100."""
    pod = {log: shlex.split(command) for log, command in commands(recipe).items()}

    for args in pod.values():
        assert args[args.index("--hf-overrides") + 1] == (
            '{"architectures": ["Gemma4ForCausalLM"]}'
        )
    attention = pod["attn.log"]
    assert attention[attention.index("--attention-backend") + 1] == "TRITON_ATTN"


@pytest.mark.parametrize("recipe", GLM_RECIPES, ids=recipe_id)
def test_glm_recipes_start_the_ffn_service(recipe: Path) -> None:
    commands_by_log = commands(recipe, POD="AFD_0")
    ffn, attention = commands_by_log["ffn.log"], commands_by_log["attn.log"]

    # FFN on the pod's first four GPUs, one torchrun node.
    assert ffn.startswith(
        "CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc-per-node=4 "
        "--nnodes=1 --node-rank=0 --master-addr=127.0.0.1 "
        "--master-port=6240 " + SERVICE
    )
    assert "--tensor-parallel-size 1 --data-parallel-size 4 " in ffn
    assert attention.startswith("CUDA_VISIBLE_DEVICES=4,5,6,7 vllm serve /models/m ")
    assert ATTENTION_STOP in attention


@pytest.mark.parametrize("recipe", GLM_RECIPES, ids=recipe_id)
def test_glm_recipes_match_the_e2e_kernel_settings(recipe: Path) -> None:
    """vLLM picks the experts kernel, which differs by GPU. Only Attention runs
    the MXFP4 linear layers, which vLLM 0.34 cannot load on SM100 as stored."""
    pod = {log: shlex.split(command) for log, command in commands(recipe).items()}
    ffn, attention = pod["ffn.log"], pod["attn.log"]

    (linear_inputs,) = (
        arg
        for arg in glm_cases.COMMON_VLLM_ARGS
        if arg.startswith("--quantization-config")
    )
    assert linear_inputs in attention
    assert linear_inputs not in ffn
    assert "--moe-backend" not in ffn + attention


@pytest.mark.parametrize("recipe", DSV4_FLASH_RECIPES, ids=recipe_id)
def test_deepseek_v4_flash_recipes_select_marlin_on_the_ffn_only(recipe: Path) -> None:
    """The FFN runs V4-Flash's MXFP4 routed experts on vLLM's Marlin kernel.
    Attention holds no routed experts and keeps vLLM's own choice."""
    pod = commands(recipe)

    assert "--moe-backend marlin " in pod["ffn.log"]
    assert "--moe-backend" not in pod["attn.log"]


def test_ffn_args_reach_the_service_as_given() -> None:
    ffn = commands(QWEN3_GRAPH, FFN_ARGS="--max-num-seqs 8")["ffn.log"]

    assert ffn.endswith("--max-num-seqs 8 --status-port 18001 ")


def test_capture_size_in_vllm_args_reaches_the_service_as_given() -> None:
    """Only the recipe's capture sizes stay off the service. One passed in
    VLLM_ARGS reaches it unchanged, and the service doesn't use it."""
    pod = commands(QWEN3_GRAPH, VLLM_ARGS="--max-cudagraph-capture-size 128")
    ffn, attention = pod["ffn.log"], pod["attn.log"]

    assert ffn.count("--max-cudagraph-capture-size") == 1
    assert "--max-cudagraph-capture-size 128 " in ffn
    assert "cudagraph_capture_sizes" not in ffn
    assert attention.count("--max-cudagraph-capture-size") == 2


@pytest.mark.parametrize("recipe", P2P_RECIPES, ids=recipe_id)
def test_p2p_recipes_keep_vllm_serve(recipe: Path) -> None:
    pod = commands(recipe, LAYOUT="2A2F")

    assert pod["ffn.log"].startswith("CUDA_VISIBLE_DEVICES=0,1 vllm serve /models/m ")
    assert pod["ffn.log"].endswith("--port 18001 ")
    assert "--shutdown-timeout" not in pod["attn.log"]


def test_worker_launch_keeps_vllm_serve_for_m2n() -> None:
    pod = commands(QWEN3_GRAPH, FFN_LAUNCH="worker")

    assert pod["ffn.log"].startswith("CUDA_VISIBLE_DEVICES=0,1 vllm serve /models/m ")
    assert pod["ffn.log"].endswith("--port 18001 ")
    assert "--shutdown-timeout" not in pod["attn.log"]
    # A `vllm serve` FFN still gets every flag Attention gets.
    assert all(flag in pod["ffn.log"] for flag in REQUEST_SHAPING)


@pytest.mark.parametrize(
    ("layout", "pod", "placement"),
    [
        ("1A1F,1A1F", "AFD_0", f"--nnodes=2 --node-rank=0 {FFN_HEAD}"),
        ("1A1F,1A1F", "AFD_1", f"--nnodes=2 --node-rank=1 {FFN_HEAD}"),
        ("4A1F,4A1F", "AFD_1", f"--nnodes=2 --node-rank=1 {FFN_HEAD}"),
        ("2A0F,0A2F", "AFD_1", "--nnodes=1 --node-rank=0 --master-addr=127.0.0.1"),
    ],
)
def test_ffn_service_runs_one_torchrun_node_per_ffn_pod(
    layout: str, pod: str, placement: str
) -> None:
    ffn = commands(QWEN3_GRAPH, LAYOUT=layout, POD=pod)["ffn.log"]

    assert placement + " --master-port=6240 " + SERVICE in ffn
    # Every rank keeps the total DP size; torchrun's RANK gives its DP rank.
    assert "--data-parallel-size 2 " in ffn
    assert "--headless" not in ffn and "--data-parallel-size-local" not in ffn


@pytest.mark.parametrize(("pod", "api_servers"), [("AFD_0", "1"), ("AFD_1", "0")])
def test_only_the_lead_attention_pod_serves_the_api(pod: str, api_servers: str) -> None:
    """vLLM rejects API servers on a headless pod, and the FFN service's parser
    rejects the front-end flag, so the launcher overrides or drops the
    recipe's ``--api-server-count``."""
    commands_by_log = commands(GLM_GRAPH, LAYOUT="4A4F,4A4F", POD=pod)
    ffn, attention = commands_by_log["ffn.log"], commands_by_log["attn.log"]

    assert attention.rsplit("--api-server-count ", 1)[1].startswith(api_servers)
    assert "--api-server-count" not in ffn


@pytest.mark.parametrize(
    ("env", "status_host"),
    [
        ({"SERVE_HOST": "0.0.0.0"}, "127.0.0.1"),
        ({"SERVE_HOST": "0.0.0.0", "FFN_STATUS_HOST": "0.0.0.0"}, "0.0.0.0"),
    ],
    ids=["serve-host", "opt-in"],
)
def test_ffn_service_management_api_needs_its_own_opt_in(
    env: dict[str, str], status_host: str
) -> None:
    pod = commands(QWEN3_GRAPH, **env)

    # SERVE_HOST opens the Attention API to clients; /stop stays on the pod.
    assert "--host 0.0.0.0 " in pod["attn.log"]
    assert f"--status-host {status_host} " in pod["ffn.log"]


def test_attention_only_pod_starts_no_ffn() -> None:
    pod = commands(QWEN3_GRAPH, LAYOUT="2A0F,0A2F", POD="AFD_0")

    assert set(pod) == {"attn.log"}
    # The FFN service on the other pod still releases its lanes with this one.
    assert ATTENTION_STOP in pod["attn.log"]


@pytest.mark.parametrize(
    ("recipe", "env", "error"),
    [
        (P2P_QWEN3, {"FFN_LAUNCH": "faas"}, SERVICE_ERROR),
        (QWEN3_GRAPH, {"FFN_TP": "2"}, SERVICE_ERROR),
        (QWEN3_GRAPH, {"FFN_LAUNCH": "service"}, "FFN_LAUNCH must be faas or worker"),
    ],
    ids=["p2p", "ffn-tp2", "unknown"],
)
def test_ffn_service_launch_errors(
    recipe: Path, env: dict[str, str], error: str
) -> None:
    result = run(recipe, **env)

    assert result.returncode == 1
    assert error in result.stderr
    assert not result.stdout
