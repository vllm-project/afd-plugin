# Graphs and Compilation

Load with the primary module contract for changes to graph capture or
compilation paths: `FULL_DECODE_ONLY` / `FULL` CUDA graph
(`v1/worker/cuda_graph.py`, GPU), ACL graph via the
`v1/worker/npu/mla_graph.py` hooks,
`_AFDCaptureEventTracker`, graph metadata preparation, and graph/eager
fallback.

Designs: `docs/design/module/attention_runtime.md`,
`docs/design/module/execution_platforms.md`.

## Feature checks

- Keep capture/replay parity: every input to a captured graph (metadata,
  buffers, connector state, ubatch keys, async CAM graph payload) must be
  identical between capture and replay; flag any capture-time-only branch that
  replay can also reach. `_AFDCaptureEventTracker` asserts that capture input
  preparation ran exactly as expected — do not accept weakening or deleting
  those assertions without a replacement guarantee.
- Respect mode scoping. GPU uses `FULL_DECODE_ONLY` where the connector
  contract says so; Ascend CAM uses `FULL`, rejects piecewise and decode-only
  modes, and requires plain MLA graph + DBO to use `FULL_DECODE_ONLY`. A change
  that lets an unsupported mode through to capture is a P1.
- Verify the scoped `UpdatableGraph.register_task` and
  `ModelAclGraphManager._updatable_graph_replay` hooks in
  `v1/worker/npu/mla_graph.py` against the pinned vLLM-Ascend source.
  Registration tags each task provider with its capture microbatch, and replay
  resolves it with that microbatch's live metadata.
- Preserve the eager escape hatch: every graph path has a tested eager
  fallback, and fallback selection is explicit config or documented platform
  behavior, not an accident of ordering. Async CAM explicitly has *no*
  automatic eager fallback: unsupported FULL configurations and mismatched
  transport parameters fail startup.
- Graph-owned resources are bounded: async CAM FULL owns a private graph pool
  and captures one graph per FFN rank on one execution stream. State resource
  implications (graph size, memory pools, capture counts) in the PR description
  and the relevant user guide; a capture change that shifts memory is a perf
  claim needing evidence.
- Async CAM graph startup is a host-only handshake
  (`afd_plugin/connectors/npu/async_cam_runtime/async_cam_startup.py`,
  `FFNGraphPlan`): the requested eager/full mode, executor error, and signature
  must agree between roles before HCCL creation, with
  `GRAPH_STARTUP_TIMEOUT_SECONDS` bounding the wait. A change to those keys is
  a cross-role protocol change.

Test graph gating and metadata parity CPU-side where possible
(`tests/unit/v1/worker/test_cuda_graph.py`, `test_npu_mla_graph.py`,
`test_async_ffn_graph.py`,
`tests/unit/connectors/npu/test_async_cam_startup.py`);
device behavior claims need the named GPU scenario (`afd-v2-graph-*`,
`afd-v2-graph-dbo-*`) or the NPU run recorded per `tests/npu/README.md`.
