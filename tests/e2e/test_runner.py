# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Host-only harness integration: real sockets, processes and signals; no devices."""

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from tests.e2e import runner
from tests.e2e.case import (
    CLEANUP_PROFILE_STRICT,
    CaseEnvironment,
    DboConfig,
    Mrv2Check,
    Phase,
)
from tests.e2e.checks.mrv2 import Mrv2Session
from tests.e2e.checks.speculative import SpeculativeTask
from tests.e2e.deployment import ServiceDeployment
from tests.e2e.models.deepseek_v2_lite import cases as v2_cases
from tests.e2e.models.deepseek_v4_flash import cases as dsv4_cases
from tests.e2e.models.deepseek_v4_flash import completions as dsv4_completions
from tests.e2e.models.deepseek_v4_flash import gpu_config as dsv4_gpu_config
from tests.e2e.models.deepseek_v4_flash import mega_cases
from tests.e2e.models.deepseek_v4_flash import test_async_cam_npu as entrypoint
from tests.e2e.models.deepseek_v4_flash.completions import CompletionTask
from tests.e2e.models.glm_5_3 import cases as glm_cases
from tests.e2e.models.mistral5 import cases as mistral5_cases
from tests.e2e.models.qwen3_6 import cases as qwen36_cases
from tests.e2e.models.qwen3_moe import cases as qwen3_cases
from tests.e2e.multi_pod import runner as multi_pod_runner
from tests.e2e.multi_pod.layout import PodLayout, Topology, plan
from tests.e2e.multi_pod.rendezvous import Rendezvous

CONCURRENT_REQUESTS = 10


CANCEL_SCRIPT = """
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tests.e2e import runner
from tests.e2e.deployment import ServiceDeployment
from tests.e2e.models.deepseek_v4_flash.cases import build_case, NPU_ASYNC_IDS

pid_path = Path(sys.argv.pop(1))

def start_services(self):
    for role in self.resolved.launch_order:
        process = subprocess.Popen(
            [sys.executable, '-c', 'import time; time.sleep(60)'],
            start_new_session=True,
        )
        self.processes.append(process)
        self.processes_by_role[role] = process
    pid_path.write_text(json.dumps([p.pid for p in self.processes]))

def host_case(case_id, environment):
    case = build_case(case_id, environment)
    return replace(case, id="host-completion-cancellation", deployment=replace(
        case.deployment, cleanup_profile="strict", termination_timeout_s=1,
    ))

# Isolate only device-service startup; execute the real task, signals and
# process cleanup. This host-only run does not qualify an NPU scenario.
ServiceDeployment.start = start_services
sys.exit(runner.case_main(host_case, NPU_ASYNC_IDS))
"""


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_cancel_blocked_requests_cleans_service_groups(
    monkeypatch, tmp_path, signum
):  # long-test: real HTTP cancellation requires owned subprocess setup and teardown
    monkeypatch.setenv("AFD_E2E_BACKEND", "npu")
    monkeypatch.setenv("AFD_E2E_DEVICES", ",".join(map(str, range(16))))
    monkeypatch.setenv("AFD_NPU_E2E_MODEL", "/models/dsv4")
    monkeypatch.setenv("HCCL_IF_IP", "192.0.2.1")
    arrived = threading.Event()
    release = threading.Event()
    lock = threading.Lock()
    request_count = 0

    class StalledServer(ThreadingHTTPServer):
        request_queue_size = 32

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            nonlocal request_count
            self.rfile.read(int(self.headers["Content-Length"]))
            with lock:
                request_count += 1
                if request_count == CONCURRENT_REQUESTS:
                    arrived.set()
            release.wait(timeout=30)

    server = StalledServer(("127.0.0.1", 0), Handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    pid_path = tmp_path / "services.json"
    command = entrypoint.build_runner_command(tmp_path / "responses.json")
    command.extend(["--api-port-base", str(server.server_port)])
    with (tmp_path / "cancel.log").open("w+") as log:
        process = subprocess.Popen(
            [sys.executable, "-c", CANCEL_SCRIPT, str(pid_path), *command[3:]],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            assert arrived.wait(timeout=15), "ten requests never reached the server"
            process.send_signal(signum)
            # Much shorter than both the HTTP timeout (300s) and the outer
            # runner cleanup deadline (240s). Exercise real signal unwinding,
            # socket cancellation and separately launched service groups.
            process.wait(timeout=10)
            log.seek(0)
            assert process.returncode == 128 + signum, log.read()
            for pid in json.loads(pid_path.read_text()):
                with pytest.raises(ProcessLookupError):
                    os.kill(pid, 0)
            results = json.loads(
                (
                    tmp_path / "responses.json" / "evaluation" / "completions.json"
                ).read_text()
            )
            assert len(results) == CONCURRENT_REQUESTS
            assert all("cancelled" in row["error"] for row in results)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            if pid_path.exists():
                for pid in json.loads(pid_path.read_text()):
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(pid, signal.SIGKILL)
            release.set()
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=5)


HOST_SERVICE = r"""
import json
import os
import re
import signal
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from pathlib import Path

arguments = sys.argv[1:]
model = arguments[arguments.index("--served-model-name") + 1]
with open(os.environ["AFD_HOST_PIDS"], "a") as log:
    log.write(str(os.getpid()) + "\n")
Path(os.environ["AFD_HOST_PIDS"]).with_name(f"{model}.json").write_text(json.dumps({
    "arguments": arguments,
    "logging_level": os.environ.get("VLLM_LOGGING_LEVEL"),
    "worker_shutdown_timeout": os.environ.get("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"),
}))
if (
    (os.environ.get("AFD_HOST_OUTCOME") == "startup-failure"
     and model.endswith("attention"))
    or (os.environ.get("AFD_HOST_OUTCOME") == "peer-startup-failure"
        and os.environ.get("AFD_E2E_POD_INDEX") == "1"
        and model.endswith("ffn"))
):
    raise SystemExit(3)
if os.environ.get("AFD_HOST_OUTCOME") == "cleanup-failure":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if "--headless" in arguments or model.endswith("-ffn"):
    # Connector-driven FFN processes have no HTTP API.
    signal.pause()
    raise SystemExit(0)
port = int(arguments[arguments.index("--port") + 1])

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"data": []}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/collective_rpc":
            # Host services expose no device execution evidence.
            self.send_error(503, "host fixture provides no device evidence")
            return
        prompt = body["messages"][0]["content"]
        operands = re.search(r"Compute (\d+) \+ (\d+)", prompt)
        repeated = re.search(r"repeated (\d+) times", prompt)
        count = int(repeated[1]) if repeated else 1
        answer = str(int(operands[1]) + int(operands[2]))
        if os.environ.get("AFD_HOST_OUTCOME") == "wrong-answer":
            answer = "incorrect"
        content = " ".join([answer] * count)
        if os.environ.get("AFD_HOST_OUTCOME") == "equation" and operands[1] == "45":
            content = "45 + 7 = 52  \n" + content
        choice = {"message": {"content": content}, "finish_reason": "stop"}
        response = {"choices": [choice], "received_prompt": prompt}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(response).encode())

    def log_message(self, *args):
        pass

class HostServer(ThreadingHTTPServer):
    # The default queue of five can refuse connections in a 32-request round.
    request_queue_size = socket.SOMAXCONN

HostServer(("127.0.0.1", port), Handler).serve_forever()
"""

HOST_EVALUATOR = r"""
import argparse
import json
import os
import signal
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--model")
parser.add_argument("--model_args")
parser.add_argument("--tasks")
parser.add_argument("--output_path")
parser.add_argument("--log_samples", action="store_true")
parser.add_argument("--num_fewshot", type=int)
parser.add_argument("--limit", type=int, default=1319)
args = parser.parse_args()
outcome = os.environ.get("AFD_HOST_OUTCOME")
if outcome == "cancel":
    print("AFD_HOST_EVALUATOR_WAITING", flush=True)
    signal.pause()
if outcome == "evaluator-error":
    raise SystemExit(7)
output = Path(args.output_path)
output.mkdir(parents=True, exist_ok=True)
result = {
    "results": {"gsm8k": {"exact_match,strict-match": 1.0}},
    "n-samples": {"gsm8k": {"effective": args.limit - (outcome == "partial-result")}},
}
(output / "results.json").write_text(json.dumps(result))
(output / "invocation.json").write_text(json.dumps(vars(args)))
print(json.dumps(result), flush=True)
"""


@pytest.fixture
def host_case_runtime(monkeypatch, tmp_path):
    """Real child-process CLI boundaries; this fixture supplies no device evidence."""
    executable = tmp_path / "host-vllm"
    executable.write_text(f"#!{sys.executable}\n" + HOST_SERVICE)
    executable.chmod(0o700)
    package = tmp_path / "stubs" / "lm_eval"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "__main__.py").write_text(HOST_EVALUATOR)
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join((str(package.parent), os.getcwd()))
    )
    monkeypatch.setenv("AFD_HOST_PIDS", str(tmp_path / "service-pids"))
    monkeypatch.delenv("AFD_GSM8K_LIMIT", raising=False)
    monkeypatch.delenv("AFD_GSM8K_THRESHOLD", raising=False)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    return CaseEnvironment(
        model="/models/host-test",
        vllm_bin=str(executable),
        device_backend="gpu",
        devices=("0", "1", "2", "3"),
        output_path=tmp_path / "result",
        api_port_base=port,
        startup_timeout=10,
    )


@pytest.mark.parametrize(
    "worker_override",
    [None, "75"],
    ids=["default-worker-timeout", "explicit-worker-timeout"],
)
def test_async_cam_shutdown_settings_reach_services_and_workers(
    monkeypatch, host_case_runtime, worker_override
):
    if worker_override is None:
        monkeypatch.delenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", raising=False)
    else:
        monkeypatch.setenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", worker_override)
    environment = replace(
        host_case_runtime,
        device_backend="npu",
        devices=tuple(str(index) for index in range(16)),
    )
    case = dsv4_cases.build_case(dsv4_cases.NPU_ASYNC_IDS[0], environment)
    # Host stubs never daemonize. Exercise owned-group cleanup here, not the
    # real CAM orphan/pidfd teardown, and keep this result out of device coverage.
    case = replace(
        case,
        id="host-async-shutdown",
        deployment=replace(case.deployment, cleanup_profile=CLEANUP_PROFILE_STRICT),
    )
    record = runner.run_case(case, environment)
    assert record["acceptance_passed"] is True
    assert record["cleanup"]["status"] == "passed"
    for role in ("attention", "ffn"):
        invocation = json.loads(
            (
                environment.output_path.parent
                / f"{case.served_model_name_prefix}-{role}.json"
            ).read_text()
        )
        arguments = invocation["arguments"]
        assert arguments[arguments.index("--shutdown-timeout") + 1] == "90"
        assert invocation["worker_shutdown_timeout"] == (worker_override or "60")
    assert record["canonical"]["deployment"]["worker_shutdown_timeout_s"] == 60
    assert record["effective"]["deployment"]["worker_shutdown_timeout_s"] == int(
        worker_override or "60"
    )
    assert record["effective"]["deployment"]["termination_timeout_s"] == 120
    if worker_override is not None:
        assert (
            record["overrides"]["VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"]
            == worker_override
        )
    for service in record["processes"]:
        with pytest.raises(ProcessLookupError):
            os.kill(service["pid"], 0)


@pytest.mark.parametrize(
    "default_dbo,attention_dbo,check_roles,expected",
    [
        pytest.param(
            None,
            DboConfig(),
            ("attention",),
            {"attention": (None, None), "ffn": None},
            id="attention-only-native-defaults",
        ),
        pytest.param(
            DboConfig(2, 8),
            DboConfig(4, 16),
            ("attention", "ffn"),
            {"attention": (4, 16), "ffn": (2, 8)},
            id="role-override-and-inherited-default",
        ),
        pytest.param(None, DboConfig(), ("ffn",), None, id="reject-disabled-role"),
    ],
)
def test_role_dbo_reaches_service_cli_before_requiring_device_evidence(
    monkeypatch, host_case_runtime, default_dbo, attention_dbo, check_roles, expected
):  # long-test: exercise configuration through launched service CLIs and the probe RPC
    environment = host_case_runtime
    monkeypatch.setenv("VLLM_LOGGING_LEVEL", "INFO")
    source = v2_cases.build_case("afd-deepep-m2n-eager-2a2f", environment)
    case = replace(
        source,
        deployment=replace(
            source.deployment,
            dbo=default_dbo,
            attention=replace(source.deployment.attention, dbo=attention_dbo),
        ),
        phases=(
            Phase(
                "evaluation", source.phases[0].task, (Mrv2Check(check_roles, dbo=True),)
            ),
        ),
    )
    if expected is None:
        with pytest.raises(ValueError, match="DBO evidence requested"):
            runner.run_case(case, environment)
        assert not (environment.output_path.parent / "service-pids").exists()
        return

    # The real probe RPC must be reached; no host fixture can qualify DBO.
    with pytest.raises(urllib.error.HTTPError, match="503"):
        runner.run_case(case, environment)
    record = json.loads((environment.output_path / "run.json").read_text())
    assert record["acceptance_passed"] is False
    assert record["cleanup"]["status"] == "passed"
    for role, thresholds in expected.items():
        invocation = json.loads(
            (
                environment.output_path.parent
                / f"{case.served_model_name_prefix}-{role}.json"
            ).read_text()
        )
        arguments = invocation["arguments"]
        assert ("--enable-dbo" in arguments) == (thresholds is not None)
        if thresholds is not None:
            assert (
                tuple(
                    int(arguments[arguments.index(flag) + 1])
                    if flag in arguments
                    else None
                    for flag in (
                        "--dbo-decode-token-threshold",
                        "--dbo-prefill-token-threshold",
                    )
                )
                == thresholds
            )
        assert invocation["logging_level"] == (
            "DEBUG" if thresholds is not None else "INFO"
        )
    for service in record["processes"]:
        with pytest.raises(ProcessLookupError):
            os.kill(service["pid"], 0)


@pytest.mark.parametrize(
    "outcome,limit,threshold,error,eligible",
    [
        ("pass", None, None, None, True),
        ("debug-samples", "3", None, None, False),
        ("debug-threshold", None, "0.1", None, False),
        ("expanded", "28", None, None, True),
        ("partial-result", None, None, "expected 7", True),
        ("evaluator-error", None, None, "exited with code 7", True),
        ("cleanup-failure", None, None, "forced SIGKILL", True),
        ("startup-failure", None, None, "exited with 3", True),
    ],
)
def test_case_runs_public_clis_and_records_qualification(
    monkeypatch,
    host_case_runtime,
    outcome,
    limit,
    threshold,
    error,
    eligible,
):  # long-test: integrates service launch, evaluator CLI, failure and resource cleanup
    environment = host_case_runtime
    monkeypatch.setenv("AFD_HOST_OUTCOME", outcome)
    if limit is not None:
        monkeypatch.setenv("AFD_GSM8K_LIMIT", limit)
    if threshold is not None:
        monkeypatch.setenv("AFD_GSM8K_THRESHOLD", threshold)
    source_id = (
        "afd-deepep-m2n-eager-2a2f"
        if outcome == "startup-failure"
        else "baseline-graph"
    )
    source = v2_cases.build_case(source_id, environment)
    case = replace(
        source,
        id="host-harness",
        deployment=replace(source.deployment, termination_timeout_s=0.5),
    )
    if error:
        with pytest.raises(RuntimeError, match=error):
            runner.run_case(case, environment)
    else:
        runner.run_case(case, environment)

    record = json.loads((environment.output_path / "run.json").read_text())
    assert record["configuration"]["eligible"] is eligible
    assert record["execution"]["status"] == ("failed" if error else "passed")
    assert record["acceptance_passed"] == (eligible and error is None)
    assert record["cleanup"]["status"] == (
        "failed" if outcome == "cleanup-failure" else "passed"
    )
    for service in record["processes"]:
        with pytest.raises(ProcessLookupError):
            os.kill(service["pid"], 0)
    if error is None:
        invocation = json.loads(
            (environment.output_path / "evaluation" / "invocation.json").read_text()
        )
        settings = record["effective"]["phases"][0]["task"]["settings"]
        assert invocation["limit"] == (int(limit) if limit else 7)
        assert invocation["num_fewshot"] == 8
        assert "max_gen_toks=512" in invocation["model_args"]
        assert settings["threshold"] == (
            float(threshold) if threshold else (0.27 if limit == "28" else 0.25)
        )


def test_case_comparison_debug_preserves_floor_without_qualifying(
    monkeypatch, host_case_runtime
):
    """Exercise the published evaluator CLI with the existing debug policy."""
    monkeypatch.setenv("AFD_GSM8K_LIMIT", "7")
    environment = host_case_runtime
    source = v2_cases.build_case("afd-deepep-m2n-nccl-eager-2a2f", environment)
    # The stub stands in for `vllm serve`, not for the FFN service.
    case = replace(
        source,
        id="host-comparison-debug",
        deployment=replace(source.deployment, ffn_service=None),
    )
    record = runner.run_case(case, environment)
    canonical = record["canonical"]["phases"][0]["task"]["settings"]
    effective = record["effective"]["phases"][0]["task"]["settings"]
    assert (canonical["sample_limit"], canonical["threshold"]) == (128, 0.27)
    assert (effective["sample_limit"], effective["threshold"]) == (24, 0.25)
    assert record["execution"]["status"] == "passed"
    assert record["configuration"]["eligible"] is False
    assert record["acceptance_passed"] is False
    assert record["cleanup"]["status"] == "passed"
    invocation = json.loads(
        (environment.output_path / "evaluation" / "invocation.json").read_text()
    )
    assert invocation["limit"] == 24
    assert "num_concurrent=12" in invocation["model_args"]
    for service in record["processes"]:
        with pytest.raises(ProcessLookupError):
            os.kill(service["pid"], 0)


CANCEL_CASE_SCRIPT = """
import os
from dataclasses import replace
from pathlib import Path
from tests.e2e.case import CaseEnvironment
from tests.e2e.models.deepseek_v2_lite.cases import build_case
from tests.e2e.runner import run_case

env = CaseEnvironment(
    model="/models/host-test", vllm_bin=os.environ["AFD_HOST_VLLM"],
    device_backend="gpu", devices=("0", "1", "2", "3"),
    output_path=Path(os.environ["AFD_HOST_OUTPUT"]),
    api_port_base=int(os.environ["AFD_HOST_PORT"]), startup_timeout=10,
)
case = replace(build_case("baseline-graph", env), id="host-harness")
run_case(case, env)
"""


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_case_cancellation_reaps_evaluator_and_service(
    monkeypatch,
    host_case_runtime,
    signum,
):  # long-test: cancellation crosses evaluator, runner and owned service process groups
    environment = host_case_runtime
    monkeypatch.setenv("AFD_HOST_OUTCOME", "cancel")
    monkeypatch.setenv("AFD_HOST_VLLM", environment.vllm_bin)
    monkeypatch.setenv("AFD_HOST_OUTPUT", str(environment.output_path))
    monkeypatch.setenv("AFD_HOST_PORT", str(environment.api_port_base))
    waiting = threading.Event()
    process = subprocess.Popen(
        [sys.executable, "-c", CANCEL_CASE_SCRIPT],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    lines = []

    def read_output():
        assert process.stdout is not None
        for line in process.stdout:
            lines.append(line)
            if "AFD_HOST_EVALUATOR_WAITING" in line:
                waiting.set()

    thread = threading.Thread(target=read_output, daemon=True)
    thread.start()
    try:
        assert waiting.wait(timeout=15), "".join(lines)
        process.send_signal(signum)
        process.wait(timeout=15)
        thread.join(timeout=5)
        assert process.returncode == 128 + signum, "".join(lines)
        record = json.loads((environment.output_path / "run.json").read_text())
        assert record["execution"]["status"] == "cancelled"
        assert record["cleanup"]["status"] == "passed"
        assert record["acceptance_passed"] is False
        for service in record["processes"]:
            with pytest.raises(ProcessLookupError):
                os.kill(service["pid"], 0)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)
        pid_path = environment.output_path.parent / "service-pids"
        if pid_path.exists():
            for pid in pid_path.read_text().splitlines():
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(int(pid), signal.SIGKILL)


@pytest.mark.parametrize("outcome", ["pass", "wrong-answer", "equation"])
def test_case_sequences_model_tasks_and_gsm8k(
    monkeypatch, host_case_runtime, outcome
):  # long-test: real concurrent HTTP task, evaluator subprocess and cleanup
    environment = host_case_runtime
    monkeypatch.setenv("AFD_HOST_OUTCOME", outcome)
    source = v2_cases.build_case("baseline-graph", environment)
    mega = mega_cases.build_case(
        "mega-2a2f-tp1", replace(environment, device_backend="npu")
    )
    repeat = next(phase for phase in mega.phases if phase.name == "repeat-decode")
    case = replace(
        source,
        id="host-model-tasks",
        phases=(
            Phase("first", CompletionTask(answer_repetitions=8)),
            repeat,
            replace(source.phases[0], name="gsm8k"),
        ),
    )
    if outcome == "pass":
        runner.run_case(case, environment)
    else:
        with pytest.raises(RuntimeError, match="wrong answer"):
            runner.run_case(case, environment)
    record = json.loads((environment.output_path / "run.json").read_text())
    assert record["cleanup"]["status"] == "passed"
    assert record["acceptance_passed"] is (outcome == "pass")
    if outcome == "pass":
        assert [phase["name"] for phase in record["phases"]] == [
            "first",
            "repeat-decode",
            "gsm8k",
        ]
        for name, indices, prefix in (
            ("first", range(10), "Compute 12 + 7."),
            (
                "repeat-decode",
                range(33, 65),
                "Output only one line of space-separated integers. "
                "Do not show the equation or explain your answer. Compute 45 + 7.",
            ),
        ):
            results = json.loads(
                (environment.output_path / name / "completions.json").read_text()
            )
            assert [item["index"] for item in results] == list(indices)
            assert results[0]["response"]["received_prompt"].startswith(prefix)
            assert all("error" not in item for item in results)
        assert record["phases"][-1]["result"]["sample_count"] == 7
    elif outcome == "equation":
        results = json.loads(
            (environment.output_path / "repeat-decode" / "completions.json").read_text()
        )
        assert results[0]["index"] == 33
        assert "wrong answer" in results[0]["error"]
        assert results[0]["response"]["choices"][0]["message"]["content"] == (
            "45 + 7 = 52  \n52 52 52 52 52 52 52 52"
        )
        assert not (environment.output_path / "gsm8k").exists()
    else:
        assert [phase["name"] for phase in record["phases"]] == ["first"]
        assert not (environment.output_path / "repeat-decode").exists()
        assert not (environment.output_path / "gsm8k").exists()


def test_dsv4_native_parity_fails_when_the_other_candidates_differ(
    tmp_path, monkeypatch
):
    """Same generated token, 19 other candidates replaced: the gap alone is 0."""

    def record(run, prefix):
        candidates = [("7", -0.01), *((f"{prefix}{i}", -20.0 - i) for i in range(19))]
        token = {
            "token": "7",
            "logprob": -0.01,
            "top_logprobs": [
                {"token": name, "logprob": logprob} for name, logprob in candidates
            ],
        }
        response = {"choices": [{"logprobs": {"content": [token]}}]}
        path = tmp_path / run / "round" / dsv4_completions.COMPLETIONS_FILE
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps([{"index": 0, "response": response}]))
        return path

    control = record("control", "a")
    same = record("same", "a")
    replaced = record("replaced", "b")
    assert dsv4_completions.logprob_parity(control, same) == (1.0, 0.0)
    assert dsv4_completions.logprob_parity(control, replaced) == (0.05, 0.0)

    # The task compares the files its requests wrote; no server runs here.
    monkeypatch.setattr(dsv4_completions, "evaluate_completions", lambda **_: None)
    task = CompletionTask(
        top_logprobs=dsv4_gpu_config.DSV4_GPU_TOP_LOGPROBS,
        logprob_tolerance=dsv4_gpu_config.DSV4_GPU_LOGPROB_TOLERANCE,
        candidate_overlap=dsv4_gpu_config.DSV4_GPU_CANDIDATE_OVERLAP,
        native_reference=str(control.parent.parent),
    )
    result = task.execute(
        base_url="", model_name="", checkpoint="", output_path=same.parent
    )
    assert (result["candidate_overlap"], result["mean_logprob_gap"]) == (1.0, 0.0)
    with pytest.raises(RuntimeError, match="0.050 of the native control's candidates"):
        task.execute(
            base_url="", model_name="", checkpoint="", output_path=replaced.parent
        )


@pytest.fixture
def multi_pod_runtime(host_case_runtime, tmp_path):
    """Real TCPStore peers and owned service/evaluator CLIs; no device simulation."""

    def run(layout, outcome):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            store_port = listener.getsockname()[1]
        environment = host_case_runtime
        children = []
        threads = []
        lines: list[list[str]] = [[], []]
        waiting = threading.Event()
        other_run = None
        if layout == "2A0F,0A2F" and outcome == "pass":
            # A different marker is not proof of a stale process or ownership
            # of this deployment's devices/ports on a shared host.
            other_run = subprocess.Popen(
                [sys.executable, "-c", "import signal; signal.pause()"],
                env={**os.environ, "AFD_E2E_RUN_ID": "host-independent-run"},
                start_new_session=True,
            )

        def read_output(index, child):
            for line in child.stdout:
                lines[index].append(line)
                if "AFD_HOST_EVALUATOR_WAITING" in line:
                    waiting.set()

        try:
            for index in range(2):
                child_env = os.environ.copy()
                child_env.update(
                    AFD_E2E_POD_INDEX=str(index),
                    AFD_HOST_OUTCOME=outcome,
                    AFD_HOST_PIDS=str(tmp_path / f"pod-{index}-pids"),
                )
                # Only the evaluator receives a weakened override. Its debug
                # verdict and effective workload must reach the other pod too.
                if outcome == "debug" and index == 0:
                    child_env["AFD_GSM8K_LIMIT"] = "3"
                command = [
                    sys.executable,
                    "-m",
                    "tests.e2e.models.qwen3_moe.cases",
                    "multi-pod",
                    "--scenario",
                    "afd-deepep-m2n-graph-2a2f",
                    "--model",
                    environment.model,
                    "--vllm-bin",
                    environment.vllm_bin,
                    "--device-backend",
                    "gpu",
                    "--devices",
                    "0,1",
                    "--output-path",
                    str(tmp_path / f"pod-{index}"),
                    "--api-port-base",
                    str(environment.api_port_base),
                    "--pod-layout",
                    layout,
                    "--run-id",
                    tmp_path.name,
                    "--store-host",
                    "127.0.0.1",
                    "--store-port",
                    str(store_port),
                    "--pod-addresses",
                    "127.0.0.1,127.0.0.1",
                    "--launch-timeout",
                    "15",
                    "--serving-timeout",
                    "15",
                    "--verdict-timeout",
                    "20",
                ]
                child = subprocess.Popen(
                    command,
                    env=child_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    start_new_session=True,
                )
                children.append(child)
                thread = threading.Thread(
                    target=read_output, args=(index, child), daemon=True
                )
                thread.start()
                threads.append(thread)
            if outcome == "cancel":
                assert waiting.wait(timeout=25), "".join(sum(lines, []))
                children[0].send_signal(signal.SIGTERM)
            for child in children:
                child.wait(timeout=45)
            for thread in threads:
                thread.join(timeout=5)
            for index in range(2):
                assert (tmp_path / f"pod-{index}" / "run.json").exists(), "".join(
                    sum(lines, [])
                )
            records = [
                json.loads((tmp_path / f"pod-{index}" / "run.json").read_text())
                for index in range(2)
            ]
            # Assert before emergency fixture cleanup so it cannot hide a leak.
            for record in records:
                for service in record["processes"]:
                    with pytest.raises(ProcessLookupError):
                        os.kill(service["pid"], 0)
            if other_run is not None:
                assert other_run.poll() is None
            return children, records, lines
        finally:
            for child in children:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)
            if other_run is not None:
                other_run.terminate()
                other_run.wait(timeout=5)
            for index in range(2):
                pids = tmp_path / f"pod-{index}-pids"
                if pids.exists():
                    for pid in pids.read_text().splitlines():
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(int(pid), signal.SIGKILL)

    return run


@pytest.mark.parametrize(
    "layout,outcome,samples",
    [
        ("2A0F,0A2F", "pass", 100),
        ("1A1F,1A1F", "pass", 100),
        ("2A0F,0A2F", "debug", 3),
        ("1A1F,1A1F", "peer-startup-failure", None),
        ("2A0F,0A2F", "evaluator-error", None),
        ("2A0F,0A2F", "cancel", None),
    ],
)
def test_multi_pod_case_coordinates_workload_and_owned_cleanup(
    multi_pod_runtime, layout, outcome, samples
):
    children, records, lines = multi_pod_runtime(layout, outcome)
    succeeded = samples is not None
    for child, record, log in zip(children, records, lines, strict=True):
        assert (child.returncode == 0) is succeeded, "".join(log)
        assert record["cleanup"]["status"] == "passed"
        assert record["acceptance_passed"] is (outcome == "pass")
        assert record["coverage"] == ["task_result", "local_liveness", "local_cleanup"]
        if succeeded:
            assert record["execution"]["status"] == "passed"
            assert record["configuration"]["eligible"] is (outcome == "pass")
            assert record["phases"][0]["result"]["sample_count"] == samples
            assert record["phases"][0]["checks"] == []
    if layout == "1A1F,1A1F":
        headless = records[1]["commands"]
        assert all("--headless" in command for command in headless.values())
        assert all("--port" not in command for command in headless.values())
    if outcome == "cancel":
        assert children[0].returncode == 128 + signal.SIGTERM
        assert records[0]["execution"]["status"] == "cancelled"


@pytest.mark.parametrize("case_id", dsv4_cases.NPU_ASYNC_IDS)
def test_async_cam_mega_selection_reaches_both_role_commands(tmp_path, case_id):
    environment = CaseEnvironment(
        model="/models/dsv4",
        vllm_bin="vllm",
        device_backend="npu",
        devices=tuple(map(str, range(16))),
        output_path=tmp_path,
    )
    case = dsv4_cases.build_case(case_id, environment)
    _, record = runner.prepare_case(case, environment)
    mega = case_id == dsv4_cases.config.DSV4_ASYNC_CAM_MEGA_SCENARIO
    for command in record["commands"].values():
        config = json.loads(command[command.index("--additional-config") + 1])
        assert (
            config["afd"]["connector_extra_config"].get("ffn_mega_moe", False) is mega
        )
        assert ("--worker-extension-cls" in command) is mega
    assert case.deployment.cleanup_profile == (
        "strict" if mega else "npu_async_cam_legacy"
    )
    assert case.phases[0].task == CompletionTask(check_answer=True)


# The DeepEP M2N families that run the FFN both on vllm serve and on the
# standalone FFN service, each with a model path for the launch commands.
FFN_SERVICE_TWIN_FAMILIES = (
    (qwen3_cases, "/models/qwen3"),
    (v2_cases, "/models/deepseek-v2-lite"),
    (qwen36_cases, "/models/qwen3_6"),
)
FFN_SERVICE_FAMILIES = (
    *FFN_SERVICE_TWIN_FAMILIES,
    (mistral5_cases, "/models/mistral5"),
)


def _family(cases) -> str:
    return cases.__name__.split(".")[-2]


@pytest.mark.parametrize(
    "cases, model, case_id",
    [
        pytest.param(cases, model, case_id, id=f"{_family(cases)}-{case_id}")
        for cases, model in FFN_SERVICE_FAMILIES
        for case_id in cases.DEEPEP_M2N_FFN_SERVICE_SCENARIOS
    ],
)
def test_ffn_service_runs_the_probe_entry_for_graph_evidence(
    tmp_path, cases, model, case_id
):
    environment = CaseEnvironment(
        model=model,
        vllm_bin="vllm",
        device_backend="gpu",
        devices=tuple(map(str, range(4))),
        output_path=tmp_path,
    )
    case = cases.build_case(case_id, environment)
    _, record = runner.prepare_case(case, environment)
    checks = case.phases[0].checks
    probed = bool(checks)
    assert probed == ("-graph-" in case_id)
    assert all(check.roles == ("attention", "ffn") for check in checks)
    ffn = record["commands"]["ffn"]
    module = ffn[ffn.index("-m", ffn.index("torch.distributed.run")) + 1]
    assert module == (
        "tests.e2e.ffn_service_evidence" if probed else "afd_plugin.ffn_faas"
    )
    assert "--worker-extension-cls" not in ffn
    assert ("--worker-extension-cls" in record["commands"]["attention"]) is probed


@pytest.mark.parametrize(
    "case_id", [case_id for case_id in glm_cases.SCENARIOS if "-dbo-" in case_id]
)
def test_glm_dbo_workload_fills_both_microbatches_on_every_rank(tmp_path, case_id):
    """vLLM replays a split graph only if every rank passes half the capture."""
    environment = CaseEnvironment(
        model="/models/glm",
        vllm_bin="vllm",
        device_backend="gpu",
        devices=tuple(map(str, range(glm_cases.GPU_COUNT))),
        output_path=tmp_path,
    )
    case = glm_cases.build_case(case_id, environment)
    task = case.phases[0].task
    if isinstance(task, SpeculativeTask):
        task = task.task
    settings = task.settings
    captured_requests = case.deployment.max_num_seqs
    requests_per_rank = settings.num_concurrent // case.deployment.attention.rank_count
    assert captured_requests // 2 < requests_per_rank <= captured_requests
    assert settings.minimum_samples >= settings.num_concurrent


def _twin(service_id: str) -> str:
    return service_id.replace("-faas-", "-", 1)


@pytest.mark.parametrize(
    "cases",
    [pytest.param(cases, id=_family(cases)) for cases, _ in FFN_SERVICE_TWIN_FAMILIES],
)
def test_every_deepep_m2n_case_has_an_ffn_service_twin(cases):
    twins = [_twin(case_id) for case_id in cases.DEEPEP_M2N_FFN_SERVICE_SCENARIOS]
    assert sorted(twins) == sorted(cases.DEEPEP_M2N_SCENARIOS)


@pytest.mark.parametrize(
    "cases, model, case_id",
    [
        pytest.param(cases, model, case_id, id=f"{_family(cases)}-{case_id}")
        for cases, model in ((qwen3_cases, "/models/qwen3"), (v2_cases, "/models/v2"))
        for case_id in cases.DEEPEP_M2N_NCCL_SCENARIOS
    ],
)
def test_nccl_cases_launch_their_ffn_service_twin_on_the_nccl_transport(
    tmp_path, monkeypatch, cases, model, case_id
):
    """Purpose: each NCCL case should launch its FFN service case's deployment
    (the FFN on the standalone service, as the ``_nccl`` recipe runs it) with
    ``transport: nccl`` on both roles."""
    monkeypatch.delenv("AFD_DEEPEP_M2N_TRANSPORT", raising=False)
    environment = CaseEnvironment(
        model=model,
        vllm_bin="vllm",
        device_backend="gpu",
        devices=tuple(map(str, range(4))),
        output_path=tmp_path,
    )
    case = cases.build_case(case_id, environment)
    _, record = runner.prepare_case(case, environment)

    assert case.deployment.ffn_service is not None
    if "-eager-dbo-" not in case_id:  # the one NCCL case without a twin
        twin = cases.build_case(case_id.replace("-nccl-", "-faas-", 1), environment)
        assert replace(case.deployment, connector_extra_config=()) == twin.deployment
    for command in record["commands"].values():
        config = json.loads(command[command.index("--additional-config") + 1])
        assert config["afd"]["connector_extra_config"] == {"transport": "nccl"}


@pytest.mark.parametrize("case_id", qwen3_cases.DEEPEP_M2N_NCCL_SCENARIOS)
def test_qwen3_nccl_cases_keep_nccl_under_the_transport_switch(
    tmp_path, monkeypatch, case_id
):
    """Purpose: with ``AFD_DEEPEP_M2N_TRANSPORT=nixl_afd``, a Qwen3 NCCL case
    should still carry only ``transport: nccl``, while its FFN service twin
    should take the switch's transport."""
    monkeypatch.setenv("AFD_DEEPEP_M2N_TRANSPORT", "nixl_afd")
    environment = CaseEnvironment(
        model="/models/qwen3",
        vllm_bin="vllm",
        device_backend="gpu",
        devices=tuple(map(str, range(4))),
        output_path=tmp_path,
    )
    case = qwen3_cases.build_case(case_id, environment)
    twin = qwen3_cases.build_case(case_id.replace("-nccl-", "-faas-", 1), environment)

    assert case.deployment.connector_extra_config == (("transport", "nccl"),)
    assert ("transport", "nixl_afd") in twin.deployment.connector_extra_config


@pytest.mark.parametrize("case_id", mistral5_cases.DEEPEP_M2N_FFN_SERVICE_SCENARIOS)
def test_mistral5_m2n_cases_take_the_transport_switch_on_both_roles(
    tmp_path, monkeypatch, case_id
):
    """Purpose: ``AFD_DEEPEP_M2N_TRANSPORT`` should set the transport of every
    Mistral 5 DeepEP M2N case on both roles, and change nothing else."""
    environment = CaseEnvironment(
        model="/models/mistral5",
        vllm_bin="vllm",
        device_backend="gpu",
        devices=tuple(map(str, range(4))),
        output_path=tmp_path,
    )
    monkeypatch.delenv("AFD_DEEPEP_M2N_TRANSPORT", raising=False)
    default = mistral5_cases.build_case(case_id, environment)
    monkeypatch.setenv("AFD_DEEPEP_M2N_TRANSPORT", "nixl_afd")
    case = mistral5_cases.build_case(case_id, environment)
    _, record = runner.prepare_case(case, environment)

    assert default.deployment.connector_extra_config == ()
    assert replace(case.deployment, connector_extra_config=()) == default.deployment
    assert len(record["commands"]) == 2
    for command in record["commands"].values():
        config = json.loads(command[command.index("--additional-config") + 1])
        assert config["afd"]["connector_extra_config"] == {"transport": "nixl_afd"}


@pytest.mark.parametrize(
    ("entry", "options"),
    [
        (runner, ()),
        (
            multi_pod_runner,
            ("--pod-layout=2A0F,0A2F", "--run-id=r", "--store-host=127.0.0.1"),
        ),
    ],
    ids=["single-host", "multi-pod"],
)
def test_scenario_runners_reject_gpu_afd_scenarios(monkeypatch, entry, options):
    """Why: they launch Ascend connectors, so a GPU run must stop before it
    starts a process or waits for the other pods."""
    argv = ["runner", "--model=m", "--scenario=afd-eager-2a2f", *options]
    argv += ["--device-backend=gpu", "--gsm8k-output-path=out"]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(ValueError, match="is an Ascend scenario"):
        entry.main()


def test_every_multi_pod_deepep_m2n_case_has_an_ffn_service_twin():
    ids = qwen3_cases.MULTI_POD_IDS
    service = [case_id for case_id in ids if "-faas-" in case_id]
    assert service
    assert sorted(map(_twin, service)) == sorted(set(ids) - set(service))


def test_ffn_service_status_ports_are_apart_from_the_prefill_and_proxy_ports(
    tmp_path,
):
    environment = CaseEnvironment(
        model="/models/qwen3",
        vllm_bin="vllm",
        device_backend="gpu",
        devices=tuple(map(str, range(6))),
        output_path=tmp_path,
    )
    case = qwen3_cases.build_case("afd-deepep-m2n-faas-eager-2a2f", environment)
    case = replace(
        case, deployment=replace(case.deployment, prefill=case.deployment.attention)
    )
    resolved = runner.deployment.resolve(case, environment)

    def port(command):
        return int(command[command.index("--port") + 1])

    assert case.deployment.ffn is not None
    ports = [
        port(resolved.command("attention")),
        port(resolved.command("prefill")),
        port(resolved.proxy_command()),
        *map(resolved.ffn_service_status_port, range(case.deployment.ffn.rank_count)),
    ]
    assert len(set(ports)) == len(ports) == 5


@pytest.mark.parametrize("afd_port", [8003, 8004, 8005, 8006])
def test_ffn_service_status_ports_miss_the_afd_and_torchrun_ports(tmp_path, afd_port):
    environment = CaseEnvironment(
        model="/models/qwen3",
        vllm_bin="vllm",
        device_backend="gpu",
        devices=tuple(map(str, range(4))),
        api_port_base=8000,
        afd_port=afd_port,
        output_path=tmp_path,
    )
    case = qwen3_cases.build_case("afd-deepep-m2n-faas-eager-2a2f", environment)
    resolved = runner.deployment.resolve(case, environment)

    service = resolved.ffn_service_command()
    master_port = int(
        next(a for a in service if a.startswith("--master-port=")).split("=")[1]
    )
    first = int(service[service.index("--status-port") + 1])
    assert case.deployment.ffn is not None
    status_ports = [first + rank for rank in range(case.deployment.ffn.rank_count)]
    assert status_ports == [
        resolved.ffn_service_status_port(rank) for rank in range(len(status_ports))
    ]
    assert not {afd_port, master_port, *range(8000, 8004)} & set(status_ports)


@pytest.mark.parametrize(
    "layout,ffn_pods",
    [
        # pod index: (--nproc-per-node, --nnodes, --node-rank, global FFN ranks)
        ("2A0F,0A2F", {1: ("2", "1", "0", [0, 1])}),
        ("1A1F,1A1F", {0: ("1", "2", "0", [0]), 1: ("1", "2", "1", [1])}),
    ],
)
def test_ffn_service_runs_one_torchrun_node_per_pod_with_ffn_ranks(
    tmp_path, layout, ffn_pods
):
    environment = CaseEnvironment(
        model="/models/qwen3",
        vllm_bin="vllm",
        device_backend="gpu",
        devices=("0", "1"),
        output_path=tmp_path,
    )
    case = qwen3_cases.build_multi_pod_case(
        "afd-deepep-m2n-faas-graph-2a2f", environment
    )
    addresses = ["pod-0.afd", "pod-1.afd"]
    # The first pod holding FFN ranks is torchrun node 0 and the M2N
    # rendezvous host, which every Attention rank must name too.
    first_ffn_pod = addresses[min(ffn_pods)]
    for pod in plan(Topology.from_case(case), PodLayout.parse(layout), addresses):
        effective, record = runner.prepare_case(case, environment, slots=pod.slots)
        commands = record["commands"]
        assert ("ffn" in commands) is (pod.index in ffn_pods)
        for command in commands.values():
            afd = json.loads(command[command.index("--additional-config") + 1])
            assert afd["afd"]["host"] == first_ffn_pod
        if "ffn" not in commands:
            continue
        ffn = commands["ffn"]
        launcher = ffn[: ffn.index("-m", ffn.index("torch.distributed.run"))]
        placement = dict(arg[2:].split("=", 1) for arg in launcher if "=" in arg)
        nproc, nnodes, node_rank, ranks = ffn_pods[pod.index]
        assert placement["nproc-per-node"] == nproc
        assert placement["nnodes"] == nnodes
        assert placement["node-rank"] == node_rank
        assert placement["master-addr"] == first_ffn_pod
        resolved = runner.deployment.resolve(effective, environment, slots=pod.slots)
        assert list(resolved.ffn_service_ranks) == ranks


STORE_OWNER_POD = r"""
import json
import sys

from tests.e2e.multi_pod.rendezvous import Rendezvous
from tests.e2e.multi_pod.runner import leave_rendezvous

port, departure_timeout_s = int(sys.argv[1]), float(sys.argv[2])
store = Rendezvous(
    host="127.0.0.1", port=port, pod_index=0, num_pods=2, poll_interval_s=0.05
)
store.set("pod-0/leaving", "1")
leave_rendezvous(store, departure_timeout_s)
print(json.dumps({key: store.get(key) for key in ("abort/1", "phase/1/cleanup")}))
"""


def test_store_outlives_a_slow_ffn_service_stop_on_a_peer_pod(tmp_path, monkeypatch):
    """Role-split teardown: pod 0 holds only Attention and leaves the store first.

    The FFN pod's launcher exits after the departure wait a Case without the
    service would get. The FFN pod must still publish its stop error and its
    cleanup and depart before pod 0 closes the store.
    """
    environment = CaseEnvironment(
        model="/models/qwen3",
        vllm_bin="vllm",
        device_backend="gpu",
        devices=("0", "1"),
        output_path=tmp_path,
    )
    case = qwen3_cases.build_multi_pod_case(
        "afd-deepep-m2n-faas-graph-2a2f", environment
    )
    service = case.deployment.ffn_service
    assert service is not None
    # Seconds instead of minutes: the stop takes 2.5 s, longer than termination
    # plus grace (1 s) and within the budget with the stop timeout (5 s).
    monkeypatch.setattr(multi_pod_runner, "DEPARTURE_GRACE_S", 0.5)
    case = replace(
        case,
        deployment=replace(
            case.deployment,
            termination_timeout_s=0.5,
            ffn_service=replace(service, stop_timeout_s=4.0),
        ),
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    store_owner = subprocess.Popen(
        [
            sys.executable,
            "-c",
            STORE_OWNER_POD,
            str(port),
            str(multi_pod_runner.case_departure_timeout(case)),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ffn_pod = Rendezvous(
            host="127.0.0.1",
            port=port,
            pod_index=1,
            num_pods=2,
            connect_timeout_s=30,
            poll_interval_s=0.05,
        )
        ffn_pod.wait_for_key("pod-0/leaving", 30)
        time.sleep(2.5)  # the FFN launcher's slow exit after /stop
        ffn_pod.publish_abort("pod 1: FFN service did not stop")
        ffn_pod.set("phase/1/cleanup", "ok")
        ffn_pod.depart()
        output, errors = store_owner.communicate(timeout=30)
    finally:
        if store_owner.poll() is None:
            store_owner.kill()
            store_owner.wait()
    assert store_owner.returncode == 0, errors
    assert "closing the store before" not in output
    assert json.loads(output.splitlines()[-1]) == {
        "abort/1": "pod 1: FFN service did not stop",
        "phase/1/cleanup": "ok",
    }


@pytest.mark.parametrize(
    "payload,missing,passed",
    [
        ("pull_mega=1 native_completed=2", None, True),
        ("pull_mega=0 native_completed=2", None, False),
        ("pull_mega=1 native_completed=0", None, False),
        ("graph_replays=2", None, False),
        ("pull_mega=1 native_completed=2", ("ffn", 7, 0), False),
        ("pull_mega=1 native_completed=2", ("attention", 1, 3), False),
    ],
)
def test_pull_mega_check_requires_native_work_on_every_rank(
    monkeypatch, tmp_path, pull_mega_probe, payload, missing, passed
):
    probe = pull_mega_probe
    case = probe.case
    evidence = [
        (role, f"window=evaluation dp_rank={dp} tp_rank={tp} {payload}")
        for role, layout in case.deployment.roles
        for dp in range(layout.dp)
        for tp in range(layout.tp)
        if (role, dp, tp) != missing
    ]
    services = SimpleNamespace(execution_evidence=evidence, ensure_alive=lambda: None)
    monkeypatch.setattr(probe, "rpc", lambda *args: None)
    monkeypatch.setattr("tests.e2e.checks.mrv2.MRV2_EVIDENCE_RPC_TIMEOUT_S", 0)
    probe.prepare()
    try:
        if passed:
            assert probe.finish(case.phases[0], services) == tuple(evidence)
        else:
            with pytest.raises(RuntimeError, match="missing MRV2|lacks live Pull"):
                probe.finish(case.phases[0], services)
    finally:
        probe.close()


@pytest.fixture
def pull_mega_probe(tmp_path):
    environment = CaseEnvironment(
        model="/models/dsv4",
        vllm_bin="vllm",
        device_backend="npu",
        devices=tuple(map(str, range(16))),
        output_path=tmp_path,
    )
    case = dsv4_cases.build_case(dsv4_cases.NPU_ASYNC_IDS[1], environment)
    return Mrv2Session(case, environment, "host-evidence-validation")


def test_pull_mega_cleanup_rejects_and_reaps_orphan(pull_mega_probe):
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        env={**os.environ, "AFD_E2E_RUN_ID": pull_mega_probe.run_id},
        start_new_session=True,
    )
    try:
        with pytest.raises(RuntimeError, match="Pull Mega orphan processes"):
            pull_mega_probe.close()
        assert process.wait(timeout=5) == -signal.SIGKILL
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


def test_pull_mega_sets_vendor_paths_before_service_start(monkeypatch):
    monkeypatch.setenv("HCCL_SOCKET_IFNAME", "eth0")
    monkeypatch.setenv("HCCL_IF_IP", "127.0.0.1")
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", "/other/vendor")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/other/lib")
    env = entrypoint.build_environment(dsv4_cases.config.DSV4_ASYNC_CAM_MEGA_SCENARIO)
    vendor = str(
        entrypoint.REPO_ROOT / "afd_plugin/_cann_ops_custom/vendors/afd-plugin"
    )
    assert env["ASCEND_CUSTOM_OPP_PATH"].split(os.pathsep) == [vendor, "/other/vendor"]
    assert env["LD_LIBRARY_PATH"].split(os.pathsep) == [
        vendor + "/op_api/lib",
        "/other/lib",
    ]
    assert env["AFD_CUST_OPAPI_LIB_PATH"] == vendor + "/op_api/lib/libcust_opapi.so"


@pytest.mark.parametrize("outcome", ["pass", "wrong-answer"])
def test_pull_mega_acceptance_records_cleanup_failure(
    monkeypatch, host_case_runtime, outcome
):
    environment = replace(
        host_case_runtime,
        device_backend="npu",
        devices=tuple(map(str, range(16))),
    )
    monkeypatch.setenv("AFD_HOST_OUTCOME", outcome)
    # Exercise the real request and cleanup paths; host stubs cannot prove NPU work.
    monkeypatch.setattr(Mrv2Session, "start", lambda self, phase: None)
    monkeypatch.setattr(Mrv2Session, "finish", lambda self, phase, services: ())
    close_services = ServiceDeployment.close

    def close_with_failure(services):
        close_services(services)
        raise RuntimeError("simulated cleanup failure")

    monkeypatch.setattr(ServiceDeployment, "close", close_with_failure)
    case = dsv4_cases.build_case(dsv4_cases.NPU_ASYNC_IDS[1], environment)
    case = replace(case, deployment=replace(case.deployment, termination_timeout_s=1))
    if outcome == "wrong-answer":
        with pytest.raises(RuntimeError, match="wrong answer"):
            runner.run_case(case, environment)
    else:
        runner.run_case(case, environment)
    record = json.loads((environment.output_path / "run.json").read_text())
    assert record["acceptance_passed"] is (outcome == "pass")
    assert record["cleanup"]["status"] == "failed"
    assert record["cleanup"]["errors"] == ["simulated cleanup failure"]


def test_humming_input_quant_env_reaches_only_the_ffn(tmp_path, monkeypatch):
    environment = CaseEnvironment(
        model="/models/qwen3",
        vllm_bin="vllm",
        device_backend="gpu",
        devices=tuple(map(str, range(4))),
        output_path=tmp_path,
    )
    case = qwen3_cases.build_case(
        qwen3_cases.DEEPEP_M2N_HUMMING_SCENARIOS[0], environment
    )
    services = ServiceDeployment(
        runner.deployment.resolve(case, environment), run_id="t"
    )
    seen = {}

    def popen(command, *, env, **kwargs):
        seen[env["AFD_E2E_PROCESS_ROLE"]] = env
        raise StopIteration

    monkeypatch.setattr(runner.deployment.subprocess, "Popen", popen)
    for role in ("attention", "ffn"):
        with pytest.raises(StopIteration):
            services.start_role(role)
    assert "VLLM_HUMMING_INPUT_QUANT_CONFIG" in seen["ffn"]
    assert "VLLM_HUMMING_INPUT_QUANT_CONFIG" not in seen["attention"]
