# MegaFFN with registered CAM resources

This path uses real registered AFD buffers. There is no Socket/local-GM
fallback. The supported integration scope is Ascend950, BF16 transport,
1 Attention rank + 1 FFN rank, TP=1, eager execution and a Persistent service.
Multi-producer PA/DA, multi-F EP and graph replay are not admitted here.

```json
{
  "connector": "CAMAsyncAFDConnector",
  "async_dp": true,
  "compute_gate_on_attention": true,
  "ffn_compute_backend": "mega_ffn",
  "mega_ffn_execution_mode": "persistent",
  "num_attention_ranks": 1,
  "num_ffn_ranks": 1,
  "connector_extra_config": {"dynamicQuant": 0}
}
```

These fields belong to `additional_config.afd`. Both roles must select the
same backend and transport geometry. Native remains the default. This recipe
requires the matching registered-buffer AFD extension, AFDBuffer and MegaKernel
Poll/DR/CS build; an old compact-CAM wheel cannot supply this binding.

## Initialization and ownership

```mermaid
flowchart TD
  Model[Loaded Target / Draft expert bundles] --> Pack[Validate and pack WeightBank]
  Pack --> Plan[FFNGraphPlan startup negotiation]
  Plan --> Init[HCCL initialization and one AFDBuffer per rank]
  Init --> Bind[Connector.prepare_megaffn_service]
  Bind --> Graph[Build graph with registered IO and private workspace]
  Graph --> Start[Start Persistent once]
  Start --> Ready[A/F startup readiness barrier]
  Ready --> Run[Host submits service epochs]
```

`MegaFFNServiceBackend.build()` validates/loads weights before collective
startup. `start()` borrows resources only after Connector registration, then
builds and starts the service graph. The startup Store carries configuration,
readiness and failure signals only; it does not notify F for each request.

`RegisteredBufferSession` owns the AFDBuffer and registration. The binding
retains that allocation as well as its Tensor views. It leases the allocation
until a successful Persistent stop. Graph-build failure before any daemon
launch releases the lease; uncertain start, submit or stop failures retain
resources. Connector close refuses to destroy a leased allocation.

## Runtime path

```mermaid
flowchart LR
  subgraph A[Attention device]
    Router[Router] --> DS[AFD DispatchSend]
    CR[AFD CombineRecv] --> Next[Next model layer]
  end
  subgraph F[FFN device]
    Poll[MegaKernel MsgPoll] --> DR[DispatchRecv]
    DR --> Planner[Device planner and WeightBank addressing]
    Planner --> Compute[Quant / GMM1 / SwiGLU / GMM2]
    Compute --> CS[CombineSend]
  end
  DS --> Poll
  CS --> CR
```

There is no Host top-k expansion, per-layer weight selection or duplicate
external DR/CS in the MegaFFN path. The existing BF16/MXFP4_E8M0 bundle
converter, layer-major WeightBank and model SwiGLU limit are reused.
The registered receive window reserves `capacity * topk` logical rows and
`cam_receive_capacity()` physical rows; the MegaKernel owner validator rejects
incompatible capacities. The current service uses the verified four-AIC/eight-AIV
partition, one source lane and 256 planner task slots.

## Paired runtime and shutdown

Use the public MegaKernel service API from MR [#873](https://open.codehub.huawei.com/innersource/Computing_Technology_Innovation_Hub_G/AI_Infra/megakernel/merge_requests/873),
commit `981b036e1d2fff71a7dae42067a09efa5505ebb2`, or a subsequent version
retaining the same API. The binding requires registered Owner resources and
`build_graph(mode="service", persistent=True, owner=..., weights=...,
model_config=..., group_name=...)`, `start_persistent()`, `submit_service()`,
`request_service_stop()`, `stop_persistent()` and `service_lifecycle()`.
Terminal `ServiceStopResult` values are control results, not FFN output Tensors.
AFD supplies model layer IDs, local expert count and SwiGLU limit; MegaKernel
owns service configuration and its private DR/CS workspace. Use the paired
repository version instead of machine-specific worktree paths. See the compact
[compatibility notes](megaffn_cam_compatibility.json) for the tested stack.

```text
Worker shutdown event -> request_service_stop() -> Device Poll Exit / Drain
-> terminal service result -> Receiver Join -> stop_persistent()
-> stop_verified=true -> release Graph/Runner references
-> Service Lease Release -> Connector Close
```

Request Stop does not release resources. Request, Join or Final Stop failure
retains the service and registered allocation; cleanup must not proceed until
Device exit is verified. F Host still submits service epochs; this is not an
unbounded autonomous Device loop.

## Validation and current boundary

Formal CAM on Ascend950PR / CANN 9.3, 1A1F, TP1, Eager and Persistent:

- Real DeepSeek-V4 first three target layers, 256 experts per layer,
  MXFP4-to-MXFP8 weights with E8M0 scales and SwiGLU Limit=10.
- Idle stop: 3 epochs / fourth empty Submit and 51 epochs / 52nd empty Submit
  returned `stopped_empty`, with Receiver Join, verified Final Stop, lease
  release and Connector Close in order. The 51 epochs are three startup
  transactions plus 48 transactions from two HTTP requests (both HTTP 200,
  eight generated tokens each). Saved outputs were unchanged across Stop.
- In-flight stop: an independent real-CAM Harness loaded the three-layer
  WeightBank and executed one layer-1 transaction, two tokens, TopK=6. Stop was
  triggered by a Device record at generation=2, stage=4, inflight=52,
  seeded=88, completed=36, rather than a sleep. It returned `stopped_drained`,
  submitted=true and completed_transactions=1. A CombineRecv output [2,4096]
  was finite and had maximum absolute error 0 against the existing reference.
  Persistent started/submitted/stopped once and reported stop_verified=true.
  After verified Stop and releasing Graph/Runner references, both ranks logged
  16 MemUnreg and 16 EndpointDestroy completions, exited 0, and left no test
  processes. An earlier Harness run drained successfully but exited 139;
  correcting Harness ownership-release order produced this 0/0 result.

The in-flight result validates a single transaction and complete exit of the
independent Harness, not in-flight shutdown of the complete vLLM HTTP server
or a concurrent Drain stress test. The latest three-layer HTTP rerun had A/F
launcher and EngineCore exit codes 0 and verified resource release, but logged
API output-handler EngineDeadError after EngineCore join; it is not a
log-error-free shutdown claim. The published final AFD Head has targeted CPU
coverage; hardware evidence used the corresponding development snapshots,
not a fresh exact-Head hardware rerun.

Native A5 exact-build Eager control remains blocked in both baseline and review
build by the AFDBuffer `prepare_combine_recv` AIV quota assertion; DS/CR was not
reached. Native FULL/Graph was not run because current Ascend950 admission
requires Eager. Native defaults remain unchanged; CPU coverage is not hardware
compatibility certification. Hosted Pre-commit has no run for this PR's
`rfc/FULL_AFD` base; the full pinned local Pre-commit run is incomplete.

Multi-producer PA/DA, multi-F EP, DBO/DSpark on this formal-CAM path, FULL/Graph
Replay, independent full-model numerical parity and performance are outside
the verified scope. The formal CAM evidence uses no Socket/local-GM fallback.
