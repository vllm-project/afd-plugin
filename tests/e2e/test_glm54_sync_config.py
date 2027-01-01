# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host-only configuration checks for the GLM-5.4 two-node sync CAMP2P case.

These tests parse the scenario and runner argv without starting a service or
touching an NPU. They are not device E2E evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.e2e import runner
from tests.e2e.models.glm_5_4.config import (
    GLM54_SYNC_EAGER_SCENARIO,
    GLM54_SYNC_GRAPH_SCENARIO,
)
from tests.e2e.models.glm_5_4.test_sync_camp2p_multi_pod import (
    POD_LAYOUT,
    build_runner_command,
)


@pytest.mark.parametrize(
    ("scenario", "graph"),
    [
        (GLM54_SYNC_EAGER_SCENARIO, False),
        (GLM54_SYNC_GRAPH_SCENARIO, True),
    ],
)
def test_configure_scenario_pins_glm54_two_node_sync_camp2p(scenario, graph):
    args = argparse.Namespace(
        scenario=scenario,
        device_backend="npu",
        gsm8k_output_path="/tmp/glm54-gsm8k",
        common_vllm_arg=[],
        attention_vllm_arg=[],
        ffn_vllm_arg=[],
    )

    runner.configure_scenario(args)

    assert args.baseline is False
    assert args.enable_dbo is False
    assert args.num_attention_ranks == 8
    assert args.num_ffn_ranks == 8
    assert args.attention_tp_size == 1
    assert args.ffn_tp_size == 1
    assert args.afd_connector == "CAMP2pAFDConnector"
    assert args.afd_async is False
    assert args.compute_gate_on_attention is False
    assert args.cuda_graph_full_decode_only is graph
    assert "--max-model-len" in args.common_vllm_arg
    assert "--no-enable-prefix-caching" in args.common_vllm_arg
    assert "--kv-cache-dtype" in args.attention_vllm_arg
    assert "--gpu-memory-utilization" in args.attention_vllm_arg
    assert "--gpu-memory-utilization" in args.ffn_vllm_arg


def test_graph_command_uses_the_recipe_capture_sizes():
    args = argparse.Namespace(
        scenario=GLM54_SYNC_GRAPH_SCENARIO,
        gsm8k_output_path="/tmp/glm54-gsm8k",
        common_vllm_arg=[],
        attention_vllm_arg=[],
        ffn_vllm_arg=[],
        device_backend="npu",
        afd_host="ffn-node",
        afd_port=6456,
        vllm_bin="vllm",
        model="/models/glm54",
        api_host="0.0.0.0",
        api_port_base=19380,
        served_model_name_prefix="glm54",
        use_decode_bench_connector=False,
    )

    runner.configure_scenario(args)
    command = runner.build_vllm_command(args, role="attention")

    compilation = json.loads(command[command.index("--compilation-config") + 1])
    assert compilation == {
        "cudagraph_capture_sizes": [8, 16, 32, 64, 128],
        "cudagraph_mode": "FULL_DECODE_ONLY",
    }
    assert "--max-cudagraph-capture-size" not in command
    assert command[command.index("--max-num-seqs") + 1] == "128"


def test_runner_argv_is_the_two_node_8a8f_case(monkeypatch):
    monkeypatch.setenv("AFD_E2E_BACKEND", "npu")
    monkeypatch.setenv("AFD_E2E_RUN_ID", "run")
    monkeypatch.setenv("AFD_E2E_STORE_HOST", "store")
    monkeypatch.setenv("AFD_E2E_GSM8K_OUTPUT", "/shared/glm54-gsm8k")
    monkeypatch.setenv("AFD_NPU_E2E_MODEL", "/models/glm54")

    command = build_runner_command(GLM54_SYNC_EAGER_SCENARIO)

    assert command[command.index("--pod-layout") + 1] == POD_LAYOUT == "8A0F,0A8F"
    assert command[command.index("--device-backend") + 1] == "npu"
    assert command[command.index("--scenario") + 1] == GLM54_SYNC_EAGER_SCENARIO
    assert "--gsm8k-output-path" in command
    assert "--store-host" in command


@pytest.mark.parametrize(
    "scenario",
    [GLM54_SYNC_EAGER_SCENARIO, GLM54_SYNC_GRAPH_SCENARIO],
)
def test_build_env_loads_native_glm_model_registrations(scenario):
    args = argparse.Namespace(
        scenario=scenario,
        device_backend="npu",
        baseline=False,
        enable_dbo=False,
        afd_async=False,
        cuda_graph_full_decode_only=False,
        collect_mrv2_execution_evidence=False,
    )

    env = runner.build_env("0,1", args)

    assert env["VLLM_PLUGINS"] == "ascend,ascend_model,afd"


def test_glm54_recipe_loads_native_glm_model_registrations():
    recipe = (
        Path(__file__).resolve().parents[2]
        / "recipe"
        / "npu"
        / "CAMP2pAFDConnector"
        / "glm_5_4"
        / "serve_role.sh"
    )

    assert "export VLLM_PLUGINS=ascend,ascend_model,afd" in recipe.read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize(
    ("role", "architecture", "expected"),
    [
        ("attention", "GlmLoopForCausalLM", "AFDGlmLoopForCausalLM"),
        (
            "attention",
            "GlmLoopForConditionalGeneration",
            "AFDGlm54TextOnlyConditionalGeneration",
        ),
        ("ffn", "GlmLoopForCausalLM", "AFDGlm54SyncFFN"),
        ("ffn", "GlmLoopForConditionalGeneration", "AFDGlm54SyncFFN"),
    ],
)
# long-test: runs four fresh-process target-stack CLI config resolutions.
def test_fresh_process_cli_config_resolution(role, architecture, expected):
    pytest.importorskip("vllm")
    pytest.importorskip("vllm_ascend")
    model = os.environ.get("AFD_NPU_E2E_MODEL")
    if not model:
        pytest.skip("AFD_NPU_E2E_MODEL is required for target-stack config resolution")
    assert model is not None
    additional_config = {
        "afd": {
            "role": role,
            "connector": "CAMP2pAFDConnector",
            "host": "127.0.0.1",
            "port": 6456,
            "num_attention_ranks": 8,
            "num_ffn_ranks": 8,
        }
    }
    script = (
        "import json\n"
        "import sys\n"
        "from vllm.engine.arg_utils import EngineArgs\n"
        "args = EngineArgs(\n"
        "    model=sys.argv[1],\n"
        "    hf_overrides={'architectures': [sys.argv[2]]},\n"
        "    additional_config=json.loads(sys.argv[3]),\n"
        "    enforce_eager=True,\n"
        "    skip_tokenizer_init=True,\n"
        "    max_model_len=4096,\n"
        ")\n"
        "config = args.create_engine_config()\n"
        "print(json.dumps(config.model_config.hf_config.architectures))\n"
    )
    env = os.environ.copy()
    env["VLLM_PLUGINS"] = "ascend,ascend_model,afd"
    env.setdefault("VLLM_USE_V1", "1")
    repo_root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(repo_root), env.get("PYTHONPATH", "")])
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            model,
            architecture,
            json.dumps(additional_config),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    resolved = json.loads(result.stdout.strip().splitlines()[-1])
    assert resolved == [expected]
