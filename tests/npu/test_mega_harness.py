# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU-only checks for Mega qualification CLI, guard, report and reference."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

from tests.e2e import runner as e2e_runner
from tests.e2e.case import Case, CaseEnvironment, Deployment, JsonValue, Phase, Role
from tests.e2e.models.deepseek_v4_flash.mega_cases import MegaPrefillTask, build_case
from tests.npu import mega_common, mega_device_guard, mega_reference, mega_report

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _fake_stat(pid: int, comm: str, state: str, start_ticks: int) -> str:
    # /proc/PID/stat places state at field 3 and start_ticks at field 22,
    # i.e. indices 0 and 19 after splitting past the final ')'.
    middle = ["0"] * 18
    return f"{pid} ({comm}) {state} {' '.join(middle)} {start_ticks} 0\n"


def _write_proc_entry(
    root: Path,
    pid: int,
    *,
    comm: str = "python3",
    state: str = "S",
    start_ticks: int = 1000,
    marker: str | None = None,
) -> Path:
    entry = root / str(pid)
    entry.mkdir(parents=True, exist_ok=True)
    (entry / "stat").write_text(_fake_stat(pid, comm, state, start_ticks))
    env = (
        f"PATH=/usr/bin\0AFD_MEGA_RESERVED_RUN={marker}\0"
        if marker is not None
        else "PATH=/usr/bin\0"
    )
    (entry / "environ").write_bytes(env.encode())
    return entry


class MegaCliAndPlanningTests(unittest.TestCase):
    def test_dry_run_entrypoints_need_no_device_packages(self) -> None:
        for module, expected_perf, expected_iters in (
            ("tests.npu.mega_precision", False, 97),
            ("tests.npu.mega_performance", True, 30),
        ):
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-m", module, "--dry-run"],
                    cwd=REPOSITORY_ROOT,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                payload = json.loads(result.stdout)
                self.assertEqual(payload["performance"], expected_perf)
                self.assertEqual(payload["iterations"], expected_iters)
                self.assertTrue(payload["dry_run"])

    def test_flash_geometry_and_full_layer_table(self) -> None:
        argv = [
            "mega_precision",
            "--hidden",
            "4096",
            "--intermediate",
            "2048",
            "--experts",
            "256",
            "--top-k",
            "6",
            "--layers",
            "43",
        ]
        with patch.object(sys, "argv", argv):
            args = mega_common.arguments(performance=False)
        self.assertEqual(
            (args.hidden, args.intermediate, args.experts, args.top_k, args.layers),
            (4096, 2048, 256, 6, 43),
        )

    def test_arguments_rejects_invalid_geometry_and_budgets(self) -> None:
        invalid_cases = (
            ["--attention-ranks", "3", "--tp", "2"],
            ["--attention-ranks", "2"],
            ["--ffn-ranks", "2"],
            ["--check-merge", "--tp", "2"],
            ["--check-merge", "--layers", "1"],
            ["--check-merge", "--iterations", "3"],
            ["--tokens", "64", "--capacity", "32"],
            ["--tp", "1", "--empty-member"],
            ["--hidden", "1000"],
            ["--experts", "260"],
            ["--top-k", "0"],
            ["--intermediate", "300"],
            ["--experts", "10", "--ffn-ranks", "4"],
            ["--relative-l2", "0"],
            ["--clamp", "nan"],
        )
        for argv in invalid_cases:
            with (
                self.subTest(argv=argv),
                patch.object(sys, "argv", ["mega_precision", *argv]),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as ctx,
            ):
                mega_common.arguments(performance=False)
            self.assertNotEqual(ctx.exception.code, 0)

    def test_merge_rejects_wrong_receipts_even_with_matching_total_routes(self) -> None:
        # Two slots from DP0 and one slot from DP1, then a second layer.
        posts = [[1, lane, layer, 2, 7, 5] for lane, layer in enumerate((0, 0, 0, 1))]
        a, b, c, d = [post[:4] + [5] for post in posts]
        mega_common.check_claims(posts, [[d], [c, a, b]], owner=1, limit=4)
        for claims in (
            [[a, b, b], [d]],
            [[a, b, d], [c]],
            [[a, b], [c], [d]],
            [[a, b, [2, *c[1:]]], [d]],
            [[a, b[:-1] + [4], c[:-1] + [6]], [d]],
        ):
            with self.subTest(claims=claims), self.assertRaises(ValueError):
                mega_common.check_claims(posts, claims, owner=1, limit=4)

    def test_token_count_handles_uniform_uneven_and_empty_member(self) -> None:
        uniform = argparse.Namespace(tokens=16, tp=2, uneven=False, empty_member=False)
        self.assertEqual(
            [mega_common.token_count(uniform, r) for r in range(4)], [16] * 4
        )

        uneven = argparse.Namespace(tokens=16, tp=2, uneven=True, empty_member=False)
        self.assertEqual(
            [mega_common.token_count(uneven, r) for r in range(4)], [16, 15, 14, 13]
        )

        empty = argparse.Namespace(tokens=16, tp=2, uneven=False, empty_member=True)
        self.assertEqual(
            [mega_common.token_count(empty, r) for r in range(4)], [16, 0, 16, 0]
        )

    def test_summarize_uses_nearest_rank_p95(self) -> None:
        stats = mega_common.summarize([float(i) for i in range(1, 21)])
        self.assertEqual(stats["count"], 20)
        self.assertEqual(stats["mean_ms"], 10.5)
        self.assertEqual(stats["median_ms"], 10.5)
        self.assertEqual(stats["p95_ms"], 19.0)
        self.assertEqual(stats["min_ms"], 1.0)
        self.assertEqual(stats["max_ms"], 20.0)


class MegaDeviceGuardTests(unittest.TestCase):
    def test_ids_validates_distinct_physical_npu_ids(self) -> None:
        self.assertEqual(mega_device_guard.ids("0,1,2,3"), ["0", "1", "2", "3"])
        for bad in ("", "0,0", "01", "a", "0,-1"):
            with (
                self.subTest(value=bad),
                self.assertRaises(argparse.ArgumentTypeError),
            ):
                mega_device_guard.ids(bad)

    def test_process_ids_parses_known_formats_and_fails_closed(self) -> None:
        labeled = "Process id : 101\nProcess id: 202\n"
        self.assertEqual(mega_device_guard.process_ids(labeled), {101, 202})

        table = (
            "| NPU Chip | Process id | Process name | Process memory |\n"
            "| 0   0    | 303        | python3      | 1024           |\n"
            "| 1   0    | 404        | python3      | 2048           |\n"
        )
        self.assertEqual(mega_device_guard.process_ids(table), {303, 404})

        self.assertEqual(
            mega_device_guard.process_ids("No running processes found in NPU 0"), set()
        )
        with self.assertRaises(RuntimeError):
            mega_device_guard.process_ids("unexpected driver telemetry output")

    def test_process_identity_handles_spaces_and_parentheses_in_comm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_proc_entry(
                root, 42, comm="vllm (worker 0)", state="R", start_ticks=98765
            )
            self.assertEqual(mega_device_guard.process_identity(root, 42), (98765, "R"))

    def test_ownership_tracks_exit_grace_pid_reuse_and_foreign_pids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_proc_entry(root, 100, start_ticks=500, marker="run-abc")
            _write_proc_entry(root, 200, start_ticks=600, marker="other-run")
            _write_proc_entry(root, 300, state="Z", start_ticks=700, marker="run-abc")

            ownership = mega_device_guard.Ownership(
                marker="run-abc", root=root, exit_grace=10.0
            )
            ownership.refresh()
            self.assertEqual(ownership.classify(100), "owned")
            self.assertEqual(ownership.classify(200), "foreign_or_unmapped")
            self.assertEqual(ownership.classify(300), "foreign_or_unmapped")
            self.assertEqual(ownership.live_owned(), [100])

            # Worker exits cleanly: recognized within exit_grace, expired afterward.
            (root / "100" / "stat").unlink()
            self.assertEqual(ownership.classify(100), "exited_owned")
            self.assertEqual(ownership.live_owned(), [])
            ownership.known[100] = (500, ownership.known[100][1] - 20.0)
            self.assertEqual(ownership.classify(100), "unmapped_or_expired")

            # PID reuse with a different start_ticks must be rejected.
            _write_proc_entry(root, 100, start_ticks=999, marker="other-run")
            self.assertEqual(ownership.classify(100), "pid_reused")

    def test_snapshot_accepts_owned_and_rejects_foreign_or_failed_npu_smi(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_proc_entry(root, 101, start_ticks=500, marker="run-ok")
            _write_proc_entry(root, 202, start_ticks=600, marker="foreign")
            ownership = mega_device_guard.Ownership("run-ok", root, exit_grace=5.0)

            ok_proc = SimpleNamespace(
                returncode=0, stdout="Process id : 101\n", stderr=""
            )
            with patch.object(
                mega_device_guard.subprocess, "run", return_value=ok_proc
            ):
                sample = mega_device_guard.snapshot(["0"], ownership)
            self.assertEqual(sample["errors"], [])
            self.assertEqual(sample["process_status"], {"0": {101: "owned"}})

            foreign_proc = SimpleNamespace(
                returncode=0, stdout="Process id : 202\n", stderr=""
            )
            with patch.object(
                mega_device_guard.subprocess, "run", return_value=foreign_proc
            ):
                sample = mega_device_guard.snapshot(["0"], ownership)
            self.assertEqual(len(sample["errors"]), 1)
            self.assertIn("foreign_or_unmapped", sample["errors"][0])

            failed_proc = SimpleNamespace(returncode=1, stdout="", stderr="bus error")
            with patch.object(
                mega_device_guard.subprocess, "run", return_value=failed_proc
            ):
                sample = mega_device_guard.snapshot(["0"], ownership)
            self.assertEqual(len(sample["errors"]), 1)
            self.assertIn("npu-smi exit 1", sample["errors"][0])


class MegaReportTests(unittest.TestCase):
    @staticmethod
    def _sample_result(
        *,
        status: str = "passed",
        marker: str | None = "marker-1",
        measurement_mode: str = "unprofiled",
        include_warmup: bool = True,
    ) -> dict:
        def make_round(phase: str, host_ms: float) -> dict:
            return {
                "phase": phase,
                "ranks": [
                    {
                        "rank": 0,
                        "atten_send_ms": host_ms * 0.4,
                        "atten_recv_ms": host_ms * 0.5,
                        "device_chain_ms": host_ms * 0.9,
                        "host_to_completion_ms": host_ms,
                    },
                    {
                        "rank": 1,
                        "mega_ffn_calls_ms": [host_ms * 0.3],
                        "host_to_completion_ms": host_ms * 0.95,
                    },
                ],
            }

        rounds = []
        if include_warmup:
            rounds.append(make_round("preflight", 99.0))
            rounds.append(make_round("warmup", 88.0))
        rounds.extend([make_round("timed", 6.0), make_round("timed", 7.0)])
        return {
            "status": status,
            "reservation": marker,
            "measurement_mode": measurement_mode,
            "accuracy_reference": "mxfp8_bf16_contract",
            "config": {
                "attention_ranks": 1,
                "ffn_ranks": 1,
                "iterations": 2,
                "relative_l2": 0.01,
                "peak_error": 0.02,
                "atol": 0.001,
            },
            "rounds": rounds,
        }

    def _run_report(
        self, result_data: dict, reservation: dict | None = None
    ) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            result_path = base / "result.json"
            out_path = base / "summary.md"
            result_path.write_text(json.dumps(result_data))
            argv = [
                "mega_report",
                str(result_path),
                "--output",
                str(out_path),
            ]
            if reservation is not None:
                evidence = base / "reservation.json"
                evidence.write_text(json.dumps(reservation))
                argv.extend(["--reservation", str(evidence)])
            with (
                patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                code = mega_report.main()
            return code, out_path.read_text()

    def test_report_excludes_preflight_and_warmup_and_accepts_valid_run(self) -> None:
        code, markdown = self._run_report(
            self._sample_result(), {"status": "passed", "marker": "marker-1"}
        )
        self.assertEqual(code, 0)
        self.assertIn("**yes**", markdown)
        self.assertIn("Included rounds: 2, exclusively `phase=timed`.", markdown)
        self.assertIn("Excluded rounds: 2 (preflight/warmup).", markdown)
        self.assertIn(
            "| all | max host-to-completion | 2 | 6.500 | 6.500 | 7.000 |", markdown
        )

    def test_report_without_reservation_is_diagnostic(self) -> None:
        for marker in (None, "marker-1"):
            with self.subTest(marker=marker):
                code, markdown = self._run_report(self._sample_result(marker=marker))
                self.assertEqual(code, 0)
                self.assertIn("**diagnostic**", markdown)
                self.assertIn("**no**", markdown)

    def test_report_rejects_invalid_unmatched_or_profiled_runs(self) -> None:
        guard = {"status": "passed", "marker": "marker-1"}
        cases = (
            (self._sample_result(), dict(guard, status="invalid")),
            (self._sample_result(), dict(guard, marker="marker-2")),
            (self._sample_result(marker=None), guard),
            (self._sample_result(marker=""), dict(guard, marker="")),
            (self._sample_result(status="failed"), guard),
            (self._sample_result(measurement_mode="diagnostic_trace"), guard),
        )
        for result, evidence in cases:
            with self.subTest(status=result["status"], evidence=evidence):
                code, markdown = self._run_report(result, evidence)
                self.assertEqual(code, 1)
                self.assertIn("**no**", markdown)

    def test_report_raises_on_missing_rounds_or_unordered_ranks(self) -> None:
        missing = self._sample_result()
        missing["config"]["iterations"] = 3
        with self.assertRaisesRegex(ValueError, "missing formal timing rounds"):
            self._run_report(missing)

        unordered = self._sample_result()
        unordered["rounds"][-1]["ranks"].reverse()
        with self.assertRaisesRegex(ValueError, "missing or unordered ranks"):
            self._run_report(unordered)


class MegaE2EContractTests(unittest.TestCase):
    def test_prefill_task_resolve_freezes_canonical_and_flags_overrides(self) -> None:
        canonical = MegaPrefillTask()
        resolved, reasons = canonical.resolve({})
        self.assertEqual(resolved, canonical)
        self.assertEqual(reasons, ())

        # Matching canonical defaults stays eligible with no override reasons.
        same, reasons = canonical.resolve(
            {"AFD_MEGA_BENCH_REQUESTS": "64", "AFD_MEGA_BENCH_RPS": "3"}
        )
        self.assertEqual(same, canonical)
        self.assertEqual(reasons, ())

        # Weakened/changed workload is frozen and classified as noncanonical.
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "subset.jsonl"
            dataset.write_text('{"prompt": "hi"}\n')
            overridden, reasons = canonical.resolve(
                {
                    "AFD_MEGA_BENCH_REQUESTS": "8",
                    "AFD_MEGA_BENCH_RPS": "1.5",
                    "AFD_MEGA_BENCH_DATASET": str(dataset),
                }
            )
            self.assertEqual(overridden.requests, 8)
            self.assertEqual(overridden.rate, 1.5)
            self.assertEqual(overridden.dataset, str(dataset.resolve()))
            self.assertIsNotNone(overridden.dataset_sha256)
            self.assertEqual(len(reasons), 3)

        for bad_env in (
            {"AFD_MEGA_BENCH_REQUESTS": "0"},
            {"AFD_MEGA_BENCH_RPS": "0"},
            {"AFD_MEGA_BENCH_RPS": "nan"},
        ):
            with self.subTest(env=bad_env), self.assertRaises(ValueError):
                canonical.resolve(bad_env)

    def test_prefill_task_execute_rejects_mutated_custom_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dataset = base / "subset.jsonl"
            dataset.write_text('{"prompt": "original"}\n')
            resolved, _ = MegaPrefillTask().resolve(
                {"AFD_MEGA_BENCH_DATASET": str(dataset)}
            )
            dataset.write_text('{"prompt": "mutated"}\n')
            with (
                patch.dict("os.environ", {"AFD_MEGA_RESERVED_RUN": "marker-1"}),
                self.assertRaisesRegex(RuntimeError, "changed after resolution"),
            ):
                resolved.execute(
                    base_url="http://127.0.0.1:8000",
                    model_name="mega-flash-attention",
                    checkpoint="/models/dsv4",
                    output_path=base / "out",
                )

    def test_runner_durable_acceptance_binds_mega_graceful_shutdown(self) -> None:
        @dataclass(frozen=True)
        class _DummyTask:
            def resolve(
                self, environment: Mapping[str, str]
            ) -> tuple[_DummyTask, tuple[str, ...]]:
                return self, ()

            def execute(
                self,
                *,
                base_url: str,
                model_name: str,
                checkpoint: str,
                output_path: Path,
            ) -> dict[str, JsonValue]:
                return {"status": "ok"}

        class _FakeProcess:
            def __init__(self, pid: int) -> None:
                self.pid = pid

            def poll(self) -> int:
                return 0

        class _FakeServices:
            def __init__(self, resolved: object, *, run_id: str) -> None:
                self.probe_arguments: tuple[str, ...] = ()
                self.probe_environment: dict[str, str] = {}
                self.processes_by_role = {
                    "attention": _FakeProcess(101),
                    "ffn": _FakeProcess(102),
                }
                self.forced_process_groups: list[int] = []
                self.forced_ffn_processes: list[int] = []

            def start(self) -> None:
                pass

            def ensure_alive(self) -> None:
                pass

            def finish(self) -> None:
                pass

            def close(self) -> None:
                pass

        class _FakeProbe:
            def __init__(self, effective: object, env: object, run_id: str) -> None:
                self.arguments: tuple[str, ...] = ()
                self.worker_environment: dict[str, str] = {}
                self.pull_mega = False

            def prepare(self) -> None:
                pass

            def start(self, phase: object) -> None:
                pass

            def finish(self, phase: object, services: object) -> list[object]:
                return []

            def close(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mega_env = CaseEnvironment(
                model="/models/dsv4",
                vllm_bin="vllm",
                device_backend="npu",
                devices=("0", "1", "2", "3"),
                output_path=root / "mega-check",
            )
            self.assertTrue(
                build_case("mega-2a2f-tp1", mega_env).require_graceful_shutdown
            )

            for label, require_graceful, forced_log, expected_accept in (
                ("mega_graceful", True, False, True),
                ("mega_forced", True, True, False),
                ("non_mega_forced_unchanged", False, True, True),
            ):
                with self.subTest(case=label):
                    out = root / label
                    out.mkdir()
                    if forced_log:
                        (out / "ffn.log").write_text(
                            "[shutdown] Executor: workers still running after "
                            "SIGTERM; sending SIGKILL count=1\n"
                        )
                    env = CaseEnvironment(
                        model="/models/dsv4",
                        vllm_bin="vllm",
                        device_backend="npu",
                        devices=("0", "1", "2", "3"),
                        output_path=out,
                    )
                    case = Case(
                        id=f"case-{label}",
                        model="DeepSeek-V4-Flash",
                        served_model_name_prefix="mega-flash",
                        deployment=Deployment(
                            backend="npu",
                            connector="CAMAsyncMegaAFDConnector",
                            attention=Role(2),
                            ffn=Role(2),
                        ),
                        phases=(Phase("smoke", _DummyTask()),),
                        require_graceful_shutdown=require_graceful,
                    )
                    with (
                        patch.object(
                            e2e_runner.deployment, "ServiceDeployment", _FakeServices
                        ),
                        patch.object(e2e_runner, "Mrv2Session", _FakeProbe),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        e2e_runner.run_case(case, env)
                    durable = json.loads((out / "run.json").read_text())
                    self.assertEqual(
                        durable["shutdown"]["status"],
                        "forced" if forced_log else "graceful",
                    )
                    self.assertIs(durable["acceptance_passed"], expected_accept)


class MegaReferenceTests(unittest.TestCase):
    torch: ClassVar[ModuleType]

    @classmethod
    def setUpClass(cls) -> None:
        if importlib.util.find_spec("torch") is None:
            raise unittest.SkipTest("CPU PyTorch is not installed")
        cls.torch = importlib.import_module("torch")

    def test_mxfp8_roundtrip_scales_and_saturates_blocks(self) -> None:
        torch = self.torch
        zeros = torch.zeros(1, 32)
        self.assertTrue(torch.equal(mega_reference.mxfp8_roundtrip(zeros), zeros))

        block = torch.full((1, 32), 2.0)
        self.assertTrue(
            torch.allclose(mega_reference.mxfp8_roundtrip(block), block, atol=0.0)
        )

    def test_expert_weight_and_request_are_deterministic(self) -> None:
        torch = self.torch
        for precision in ("mxfp4", "mxfp8"):
            with self.subTest(precision=precision):
                a = mega_reference.expert_weight(
                    seed=603,
                    layer=0,
                    expert=1,
                    projection=1,
                    rows=64,
                    columns=128,
                    precision=precision,
                )
                b = mega_reference.expert_weight(
                    seed=603,
                    layer=0,
                    expert=1,
                    projection=1,
                    rows=64,
                    columns=128,
                    precision=precision,
                )
                for left, right in zip(a, b, strict=True):
                    self.assertTrue(torch.equal(left, right))

        _, ids, weights = mega_reference.request(
            seed=603,
            rank=0,
            iteration=0,
            tokens=8,
            hidden=64,
            experts=8,
            top_k=2,
            routing="hotspot",
        )
        self.assertEqual(ids.unique().tolist(), [0, 1])
        self.assertTrue(torch.allclose(weights.sum(dim=1), torch.full((8,), 1.5)))

    def test_references_and_compare_detect_residuals_nan_empty_and_shape(self) -> None:
        torch = self.torch
        x, ids, scores = mega_reference.request(
            seed=603,
            rank=0,
            iteration=0,
            tokens=4,
            hidden=64,
            experts=4,
            top_k=2,
            routing="random",
        )
        contract, ideal = mega_reference.references(
            x,
            ids,
            scores,
            seed=603,
            layer=0,
            hidden=64,
            intermediate=64,
            precision="mxfp4",
            clamp=10.0,
        )
        self.assertEqual(contract.shape, (4, 64))
        self.assertEqual(ideal.shape, (4, 64))

        exact = mega_reference.compare(
            contract, contract, relative_l2=0.01, peak_error=0.02, atol=0.001
        )
        self.assertTrue(exact["passed"])
        self.assertEqual(exact["max_abs"], 0.0)

        perturbed = mega_reference.compare(
            contract + 1.0, contract, relative_l2=0.01, peak_error=0.02, atol=0.001
        )
        self.assertFalse(perturbed["passed"])

        bad = contract.clone()
        bad[0, 0] = float("nan")
        nan_result = mega_reference.compare(
            bad, contract, relative_l2=0.01, peak_error=0.02, atol=0.001
        )
        self.assertFalse(nan_result["passed"])
        self.assertFalse(nan_result["finite"])

        empty = torch.zeros(0, 64)
        empty_result = mega_reference.compare(
            empty, empty, relative_l2=0.01, peak_error=0.02, atol=0.001
        )
        self.assertTrue(empty_result["passed"])

        with self.assertRaises(ValueError):
            mega_reference.compare(
                torch.zeros(2, 64),
                contract,
                relative_l2=0.01,
                peak_error=0.02,
                atol=0.001,
            )


if __name__ == "__main__":
    unittest.main()
