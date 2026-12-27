#!/usr/bin/env python3
"""Phase 3 CAM V2 operator-level graph-replay experiment harness (Ascend 950 / A5).

Validates the device-side generation lowering contract, variable valid tokens
inside fixed Graph Capture Size buffers, zero-token protocol participation,
single-window reuse vs dual-window independence, multi-layer sequence with
capture-size switching, and clean teardown — WITHOUT modifying production code.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch_npu  # noqa: F401


def check_capabilities(so_path: str | None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch": torch.__version__,
        "npu_count": torch.npu.device_count(),
        "device_0": torch.npu.get_device_name(0) if torch.npu.device_count() > 0 else None,
        "has_npu_graph": hasattr(torch.npu, "NPUGraph"),
        "has_graph_ctx": hasattr(torch.npu, "graph"),
        "so_path": so_path,
        "so_loaded": False,
        "so_error": None,
    }
    if so_path and Path(so_path).exists():
        try:
            ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
            info["so_loaded"] = True
        except OSError as exc:
            info["so_error"] = str(exc)
    return info


class SimulatedCamV2ControlPlane:
    """Device-side mirror of AfdDispatchReady / AfdReturnControl (128B aligned).

    Used to verify ACLGraph / NPUGraph capture+replay semantics on Ascend950DT
    for the exact contract that DS/CR arch35_v2 kernels must uphold.
    """

    def __init__(self, device: torch.device, num_windows: int = 2) -> None:
        self.device = device
        self.num_windows = num_windows
        # Per-window device-side continuous generation counter (initialized to 0)
        self.window_gen = torch.zeros((num_windows,), dtype=torch.int64, device=device)
        # Ready control plane per window: [gen, valid_tokens, layer_id]
        self.ready = torch.zeros((num_windows, 3), dtype=torch.int64, device=device)
        # Return control plane per window: [gen, valid_tokens, completed]
        self.ret = torch.zeros((num_windows, 3), dtype=torch.int64, device=device)
        # Host-updated device scalar valid token count (single update per step)
        self.valid_tokens = torch.zeros((1,), dtype=torch.int64, device=device)
        self.one = torch.ones((1,), dtype=torch.int64, device=device)

    def emit_ds_cr_pair(
        self,
        buf_in: torch.Tensor,
        buf_out: torch.Tensor,
        window: int,
        layer_id: int,
        gen_history: torch.Tensor | None = None,
        hist_idx: int = 0,
    ) -> None:
        # Fused DS contract: advance per-window generation on device EVEN if valid_tokens == 0
        self.window_gen[window : window + 1].add_(self.one)
        gen = self.window_gen[window : window + 1]
        self.ready[window, 0:1].copy_(gen)
        self.ready[window, 1:2].copy_(self.valid_tokens)
        self.ready[window, 2].fill_(layer_id)
        # Fixed-capacity masked copy simulating payload dispatch/return (zero padding leak)
        cap = buf_in.shape[0]
        idx = torch.arange(cap, device=self.device, dtype=torch.int64).unsqueeze(1)
        mask = (idx < self.valid_tokens).to(buf_in.dtype)
        buf_out.copy_(buf_in * mask)
        # CR contract: read ready.generation (never recompute) and publish to return plane
        self.ret[window, 0:1].copy_(self.ready[window, 0:1])
        self.ret[window, 1:2].copy_(self.ready[window, 1:2])
        self.ret[window, 2:3].copy_(self.ready[window, 0:1])
        if gen_history is not None:
            gen_history[hist_idx : hist_idx + 1].copy_(self.ret[window, 0:1])


def run_baseline_probe(device_idx: int) -> dict[str, Any]:
    torch.npu.set_device(device_idx)
    device = torch.device(f"npu:{device_idx}")
    results: dict[str, Any] = {"device": torch.npu.get_device_name(device_idx), "tests": {}}

    def capture_ds_cr(cp: SimulatedCamV2ControlPlane, cap: int, pairs: list[tuple[int, int]]):
        buf_in = torch.ones((cap, 64), dtype=torch.bfloat16, device=device)
        buf_out = torch.zeros((cap, 64), dtype=torch.bfloat16, device=device)
        hist = torch.zeros((len(pairs),), dtype=torch.int64, device=device)
        # Warmup once on the SAME continuous state (no separate warmup band!)
        s = torch.npu.Stream(device=device)
        s.wait_stream(torch.npu.current_stream(device))
        with torch.npu.stream(s):
            for i, (w, lid) in enumerate(pairs):
                cp.emit_ds_cr_pair(buf_in, buf_out, w, lid, hist, i)
        torch.npu.current_stream(device).wait_stream(s)
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=s):
            for i, (w, lid) in enumerate(pairs):
                cp.emit_ds_cr_pair(buf_in, buf_out, w, lid, hist, i)
        return g, buf_in, buf_out, hist

    # Test 1: 100 and 1000 consecutive graph replays — strict generation progression
    cp1 = SimulatedCamV2ControlPlane(device, num_windows=1)
    cp1.valid_tokens.fill_(64)
    g1, _, _, hist1 = capture_ds_cr(cp1, 64, [(0, 0)])
    base_after_capture = int(cp1.window_gen[0].item())
    seen_100 = []
    for _ in range(100):
        g1.replay()
        seen_100.append(int(hist1[0].item()))
    torch.npu.synchronize(device)
    assert seen_100 == list(range(base_after_capture + 1, base_after_capture + 101)), seen_100[:5]
    seen_1000_end = None
    for _ in range(900):
        g1.replay()
    torch.npu.synchronize(device)
    seen_1000_end = int(hist1[0].item())
    assert seen_1000_end == base_after_capture + 1000
    results["tests"]["t1_replay_100_1000"] = {
        "pass": True,
        "after_capture": base_after_capture,
        "after_100": seen_100[-1],
        "after_1000": seen_1000_end,
    }

    # Test 2: Eager -> Capture -> Replay -> Eager shared continuous counter
    cp2 = SimulatedCamV2ControlPlane(device, num_windows=1)
    cp2.valid_tokens.fill_(32)
    b_in = torch.ones((32, 64), dtype=torch.bfloat16, device=device)
    b_out = torch.zeros((32, 64), dtype=torch.bfloat16, device=device)
    cp2.emit_ds_cr_pair(b_in, b_out, 0, 0)
    eager1 = int(cp2.ret[0, 0].item())
    g2, _, _, hist2 = capture_ds_cr(cp2, 32, [(0, 0)])
    after_cap = int(cp2.window_gen[0].item())
    g2.replay()
    torch.npu.synchronize(device)
    rep1 = int(hist2[0].item())
    cp2.emit_ds_cr_pair(b_in, b_out, 0, 0)
    eager2 = int(cp2.ret[0, 0].item())
    assert eager1 == 1 and after_cap >= 2 and rep1 == after_cap + 1 and eager2 == rep1 + 1
    results["tests"]["t2_eager_capture_replay_eager"] = {
        "pass": True,
        "seq": [eager1, after_cap, rep1, eager2],
    }

    # Test 3: Variable valid tokens within fixed capture size (incl. 0-token)
    cp3 = SimulatedCamV2ControlPlane(device, num_windows=1)
    g3, b3_in, b3_out, hist3 = capture_ds_cr(cp3, 128, [(0, 0)])
    prev = int(cp3.window_gen[0].item())
    vt_results = []
    for vt in [128, 64, 17, 1, 0]:
        cp3.valid_tokens.fill_(vt)
        b3_in.fill_(1.0)
        g3.replay()
        torch.npu.synchronize(device)
        cur_gen = int(hist3[0].item())
        active_rows = int((b3_out[:, 0] != 0).sum().item())
        assert cur_gen == prev + 1, f"vt={vt} gen {cur_gen} != {prev + 1}"
        assert active_rows == vt, f"vt={vt} active_rows={active_rows}"
        prev = cur_gen
        vt_results.append({"valid_tokens": vt, "gen": cur_gen, "active_rows": active_rows})
    results["tests"]["t3_variable_tokens_and_zero"] = {"pass": True, "steps": vt_results}

    # Test 4: Single-window reuse vs Dual-window M0/M1 independence
    cp4 = SimulatedCamV2ControlPlane(device, num_windows=2)
    cp4.valid_tokens.fill_(32)
    g4, _, _, hist4 = capture_ds_cr(cp4, 32, [(0, 0), (1, 0), (0, 1)])
    base0, base1 = int(cp4.window_gen[0].item()), int(cp4.window_gen[1].item())
    g4.replay()
    torch.npu.synchronize(device)
    g_seq = hist4.cpu().tolist()
    assert g_seq == [base0 + 1, base1 + 1, base0 + 2], g_seq
    results["tests"]["t4_dual_window_independence"] = {
        "pass": True,
        "base": [base0, base1],
        "replay_seq": g_seq,
    }

    # Test 5: Multi-layer DS/CR sequence + capture-size switching [32, 128]
    cp5 = SimulatedCamV2ControlPlane(device, num_windows=2)
    pairs = [(0, lid) for lid in range(4)]
    g5_32, _, _, h5_32 = capture_ds_cr(cp5, 32, pairs)
    g5_128, _, _, h5_128 = capture_ds_cr(cp5, 128, pairs)
    base5 = int(cp5.window_gen[0].item())
    cp5.valid_tokens.fill_(16)
    g5_32.replay()
    cp5.valid_tokens.fill_(96)
    g5_128.replay()
    torch.npu.synchronize(device)
    assert h5_32.cpu().tolist() == [base5 + 1, base5 + 2, base5 + 3, base5 + 4]
    assert h5_128.cpu().tolist() == [base5 + 5, base5 + 6, base5 + 7, base5 + 8]
    results["tests"]["t5_multilayer_and_size_switch"] = {
        "pass": True,
        "size_32_gens": h5_32.cpu().tolist(),
        "size_128_gens": h5_128.cpu().tolist(),
    }

    # Test 6: Clean teardown
    torch.npu.synchronize(device)
    del g1, g2, g3, g4, g5_32, g5_128, cp1, cp2, cp3, cp4, cp5
    torch.npu.empty_cache()
    results["tests"]["t6_clean_shutdown"] = {"pass": True}
    results["all_pass"] = all(t["pass"] for t in results["tests"].values())
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["check", "baseline-probe"], default="check")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--so-path", type=str, default=os.environ.get("CAM_V2_SO_PATH"))
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    if args.mode == "check":
        out = check_capabilities(args.so_path)
    else:
        out = run_baseline_probe(args.device)

    text = json.dumps(out, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text + "\n")
    if args.mode == "baseline-probe" and not out.get("all_pass", False):
        sys.exit(1)


if __name__ == "__main__":
    main()
