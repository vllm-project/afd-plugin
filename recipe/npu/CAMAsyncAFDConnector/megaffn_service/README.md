# MegaFFN with registered CAM resources

This path uses real registered AFD buffers. There is no Socket/local-GM
fallback. The supported integration scope is Ascend950, BF16 transport,
eager execution and a Persistent service. AFD does not whitelist A/F rank-count
pairs for this backend. The tested topologies are 1A1F and 2A2F with TP=1;
accepting another configuration does not certify it on hardware. Graph replay
is not admitted by the registered-buffer path.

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
same backend and transport geometry. For 2A2F, set both rank counts to 2.
Native remains the default. This recipe
requires the matching registered-buffer AFD extension, AFDBuffer and MegaKernel
Poll/DR/CS build; an old compact-CAM wheel cannot supply this binding.

## Migrating an existing deployment

**Omitting `megaffn_core_config` now selects `auto`.** The same launch command
can therefore produce a different core allocation. Previously, registering
8 communication AIVs limited each F to 4 compute AICs. Each F now sizes its
compute budget from local device and process limits. This keeps the transport
width from capping the number of complete MIX groups available for computation.

1. Before restarting the workers, deploy a matching MegaFFN Python package,
   native binding, builder, Host runtime and AICPU manager on every F.
   The registered-owner service API alone is insufficient. Check the
   [required interfaces](#paired-runtime-and-shutdown) below. An older runtime
   without the device-aware budget resolver fails before HCCL group creation,
   even when this option is omitted.
2. Keep `{"dynamicQuant": 0}` for automatic sizing. To set a fixed budget, add
   `megaffn_core_config` to `additional_config.afd.connector_extra_config`
   on both roles. The following example requests 9 total AICs
   per F, including one Poll group, leaving 8 complete MIX groups.

   ```json
   {
     "dynamicQuant": 0,
     "megaffn_core_config": {
       "mode": "manual",
       "communication_aiv_num": 8,
       "aic_num": 9
     }
   }
   ```

3. Restart A and F together. Check the `CAM cores` logs for the same
   `requested_aivs` on all ranks and the resolved `aic_num` on each F.
   Manual budgets that exceed local capacity fail without silent fallback.

`mode` defaults to `auto`. Set `aic_num` only in `manual` mode.
`communication_aiv_num` defaults to 8 and must be a positive even integer
up to 64. A needs twice that many AIVs for concurrent DispatchSend and
CombineRecv. F must fit the communication subset within its compute groups.
Only the communication width must match across ranks for this option.

## Initialization and ownership

```mermaid
flowchart TD
  Model[Loaded Target / Draft expert bundles] --> Pack[Validate and pack WeightBank]
  Pack --> Plan[FFNGraphPlan startup negotiation]
  Plan --> Cores[Check communication width and admit each local core budget]
  Cores --> Init[HCCL initialization and one AFDBuffer per rank]
  Init --> Bind[Connector.prepare_megaffn_service]
  Bind --> Graph[Build graph with registered IO and private workspace]
  Graph --> Check[Check launch thread and actual MIX stream limits]
  Check --> Start[Start Persistent once]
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
incompatible capacities. DR and CS use a subset of the Consumer AIVs when
the registered communication width is smaller than the compute allocation.
These AIVs can still participate in computation. The service starts with
256 planner task slots. Source lanes come from the registered owner.
AFD maps Attention ranks first, followed by FFN ranks, and records each source
lane's DP/TP member identity. Experts use contiguous, even F-rank shards.

## Configuration constraints and validation scope

- AFD retains the existing model/runtime checks: positive role sizes, valid
  role-local rank, routed experts divisible by F ranks, linear expert placement,
  and F TP=1. Attention TP must match `attn_ranks_per_dp`; its per-rank token
  layout and capacity checks still apply. Wider Attention TP is not certified
  by the TP1 regressions below.
- The paired AFDBuffer/HCCL implementation requires an even communication-domain
  rank count. Thus 1A2F cannot initialize with that library. Its constructor
  also checks rank identities, expert geometry and memory/core budgets. These
  checks remain in the resource owner, not a duplicate AFD topology whitelist.
- AFDBuffer validates lane/transaction geometry and whole-expert row capacity.
  MegaKernel validates its own lane, layer/expert-directory, task-slot and core
  limits. Removing the AFD whitelist does not bypass any of these checks.
- 4A4F, 2A4F and other configurations may proceed to component validation but
  have not been tested here. PA/DA, DBO, DSpark and Graph remain outside this
  Multi-F regression; no implementation was added for them.

## Paired runtime and shutdown

- Before HCCL initialization, AFD checks communication width across ranks and
  A-side AIV availability. Each F calls
  `resolve_aic_budget(device_id=..., communication_aivs=..., requested=...)`
  from `blockrt.models.mega_ffn.cam_service`.
  MegaFFN checks AIC, AIV and AICPU resources and returns a local AIC budget
  including Poll. AFD passes `requested=None` for auto and propagates admission
  failures to peers before any rank enters HCCL.
- After registration, AFD passes the resolved budget through the binding to
  `MegaFfnRunner.build_graph(mode="service", persistent=True, owner=...,
  weights=..., model_config=..., group_name=..., aic_num=...)`.
  The owner supplies the registered communication width. MegaFFN checks the
  launch thread and the actual MIX stream before launching Persistent.
- The service also requires `start_persistent()`, `submit_service()`,
  `request_service_stop()`, `stop_persistent()` and `service_lifecycle()`.
  Multi-F additionally requires zero-row CONTROL admission, publication
  budgeting, cross-generation lane reuse and internal Poll Snapshot ABI 3.

Terminal `ServiceStopResult` values are control results, not FFN output Tensors.
AFD supplies model layer IDs, local expert count and SwiGLU limit; MegaKernel
owns service configuration and its private DR/CS workspace. The
[compatibility notes](megaffn_cam_compatibility.json) distinguish current API
requirements from the historical device tests below.

```text
Worker shutdown event -> request_service_stop() -> Device Poll Exit / Drain
-> terminal service result -> Receiver Join -> stop_persistent()
-> stop_verified=true -> release Graph/Runner references
-> Service Lease Release -> Connector Close
```

Request Stop does not release resources. Request, Join or Final Stop failure
retains the service and registered allocation; cleanup must not proceed until
Device exit is verified. F Host still submits service epochs; this is not an
unbounded autonomous Device loop. Managed Submit waits for a real completion
without a fixed idle timeout. A peer disappearing does not itself cancel that
wait: Worker shutdown must issue Request Stop. Runtime errors are propagated
when the SDK/Device completion path reports them. A dead or nonresponsive
Device can still prevent Submit/Final Stop from completing; retain resources
in that case. This is not a watchdog or automatic fault-recovery mechanism.

Multi-source epochs use a publication budget rather than waiting for every
source. A real Ready with no local expert route is a CONTROL transaction: DR/CS
complete its handshake without Quant/GMM. Retirement advances the actual
source identities only after CS completion. Compatible sources may be grouped
into one departure. `completed_transactions` counts those departures, not DS
calls; sum source publications separately when comparing A/F ledgers.

Poll Snapshot ABI 3 is internal to MegaKernel, not the AFD wire protocol. Build
and deploy the matching Host, AICPU, callback and Device ELF together. The
paired build verifier checks the snapshot-definition hash and bundle/overlay
hashes before activation; do not mix ABI 2 and ABI 3 artifacts.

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

PA/DA, DBO/DSpark on this formal-CAM path, FULL/Graph
Replay, independent full-model numerical parity and performance are outside
the verified scope. The formal CAM evidence uses no Socket/local-GM fallback.

## Multi-F regression

The isolated A5/CANN 9.3 build passed formal 2A2F real three-layer inference:
four HTTP 200 responses with eight generated tokens each, 108 matching DS/CR
publications and 96 business FFN comparisons (270 rows). Maximum absolute
FFN error was 0.001953125 and maximum relative L2 error was 0.000814264.
F0 handled four zero-route CONTROL publications; F1 handled six. Both recorded
108 departures in this rerun and stopped idle with `stop_verified=true`.

Both mirrored in-flight Drain cases passed with 512 tokens per source: F0
computes/F1 handles CONTROL, then the reverse. A real `stage=6, inflight=8`
observation triggered Stop in each case. The compute F returned
`stopped_drained` with two completed transactions, both CombineRecv outputs
passed numerical comparison, and all four ranks exited 0 after final Stop,
lease release, Connector close and Process Group destruction.

The six-publication skew regression also passed: A0 completed two requests
before A1's first Dispatch, with different layer orders, mixed routes and
zero-route transactions. Both F ranks retired six departures, verified Final
Stop and released their resources. This exercises source independence and
cross-generation lane reuse, not a throughput benchmark.

The 1A1F regression passed four HTTP requests, 99 DS/CR pairs, 96 business FFN
comparisons and idle Stop. Its HTTP run preceded the final multi-lane admission
budget fix; the final build separately passed 1A1F in-flight Drain with exact
reference output and both ranks exiting 0. The budget regression covers the
new multi-lane race; an unaffected 1A1F HTTP run was not repeated.

In the earlier 2A2F run, F0 recorded 107 departures for 108 source publications:
one departure combined two sources for the same layer/expert. This is a
count-unit difference, not a missing completion. Keep both units in diagnostics.
All results used development snapshots with uncommitted Multi-F changes, not a
claim that the prerequisite commit alone contains this implementation. Shared
cards were used for functional validation only. The previously noted vLLM API
output-handler shutdown message remains separate from successful worker and
resource teardown; no error-free whole-server or performance claim is made.
