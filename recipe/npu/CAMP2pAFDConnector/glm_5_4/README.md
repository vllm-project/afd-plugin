# GLM-5.4 two-node synchronous CAMP2P (8A8F)

Two-node deployment with 8 Attention NPUs and 8 FFN NPUs, using synchronous
CAMP2P, DP8/TP1. The FFN role owns the gate and shared experts; the Attention
role owns the text-only GLM-5.4 loop and serves the OpenAI endpoint. Start the
FFN process first, then start Attention without waiting for FFN HTTP readiness.

This is an Ascend-only recipe. The synchronous path is synchronous CAMP2P; the
asynchronous Mega connector, asynchronous graph, DBO, multimodal input and
prefill/decode disaggregation are outside this recipe's scope.

## Software pins and dependency

Use the following public, fixed revisions. Do not substitute an unpinned
"GLM backport" branch:

| Component | Fixed revision |
| --- | --- |
| vLLM | `v0.36.0` at `770a0d5eab903ce8c34f7fd24334cb190dabae94` |
| vLLM-Ascend | public branch `Pingzii/vllm-ascend:glm54-036-native` at `36ac1ea974cad2eabe73d5b59bff6e78161ccf06` |
| AFD plugin | this branch (`codex/glm54-camp2p-adapter`) with the GLM-5.4 native adapter and the reviewed 0.36 loop seams |

The Ascend candidate is a public fork revision, not upstream `main`. Its native
GLM path composes the public native work in vllm-project/vllm-ascend PR #28115
(head `16f4907ce32b5927a1a5338e20eb1bc729f6ea95`) and PR #28372
(`9cc3bae85b9791a3c1ac748b96ec1b18276ee444`, `e0bdffce89cfae26f99350901d8f891e07c763f4`).
Record the exact commit you build and install; a missing native GVK/MRoPE
backport is not equivalent to this recipe.

No CAM vendor package is required for CAMP2P. The plugin's A2E/E2A operators and
the native GLM-5.4 module must be built for the node's Ascend 950 CANN and
`torch_npu` environment. The 0.36 registrations are:

| Checkpoint architecture | Attention registered name |
| --- | --- |
| `GlmLoopForCausalLM` | `AFDGlmLoopForCausalLM` |
| `GlmLoopForConditionalGeneration` | `AFDGlm54TextOnlyConditionalGeneration` |

The FFN registered name is `AFDGlm54SyncFFN` for both checkpoint architecture
forms.

## Quantization and checkpoint

The tested 0.36 synchronous record used the config-converted
`GLM-5.4-OPD-w4a4-mxfp4-gptq-ceilx-r32-w4a8` checkpoint. The routed experts
across its 76 layers are all `W4A8_MXFP` (group-32 E8M0 scale, with 58,368 `.weight` and 58,368
`.weight_scale` entries; all routed entries are U8). Non-expert modules are not
all W4A8: they include 1,150 W8A8_MXFP8 and 995 `FLOAT` entries. It is therefore
**not** an official all-W4A8 checkpoint and must not be described as one.

The native A role owns `kv_b_proj` dequantization for channelwise FP8
(`weight_scale`) and group-32 MXFP8 (`weight_scale_inv`); the adapter keeps the
scale-presence preflight. Do not delete the scale tensors or force `kv_b_proj`
to an unquantized view on either branch.

The mixed routed-W4A8/W8A8 prelude checkpoints do not satisfy the asynchronous
Mega connector's homogeneous routed-expert requirement; they are not this
synchronous recipe's configuration.

## Topology and ports

| Role | NPUs | DP / TP | API port | AFD rendezvous |
| --- | ---: | --- | ---: | --- |
| FFN (`serve_ffn.sh`) | 8 | DP8 / TP1 | `F_API_PORT` (default 18001) | F node address: `AFD_PORT` |
| Attention (`serve_attention.sh`) | 8 | DP8 / TP1 | `A_API_PORT` (default 18081) | F node address: `AFD_PORT` |

CAMP2P rendezvous is the first FFN rank, so `F_HOST` is the AFD `host` for both
roles. The Attention node must be able to reach `F_HOST` on `AFD_PORT` and both
nodes must reach each other's HCCL data interface. Set `HCCL_SOCKET_IFNAME` to
the interface on each node; scripts derive `HCCL_IF_IP` from `F_HOST` on FFN and
`A_HOST` on Attention.

## Launch

Run the FFN command on the FFN node first. `DEVICES` is the list of eight local
NPU IDs; `MODE` is `eager` or `graph`. The launch scripts and the retained
multi-pod runner set `VLLM_PLUGINS=ascend,ascend_model,afd`: `ascend_model`
registers the native `GlmLoopForCausalLM` / `GlmLoopForConditionalGeneration`
architectures before vLLM resolves the checkpoint, while `afd` applies the
role-local config hooks after platform initialization.

```bash
cd /path/to/afd-plugin
MODEL_PATH=/models/GLM-5.4-OPD-w4a4-mxfp4-gptq-ceilx-r32-w4a8 \
F_HOST=<ffn-node-address> A_HOST=<attention-node-address> \
HCCL_SOCKET_IFNAME=<hcc-data-interface> DEVICES=0,1,2,3,4,5,6,7 \
MODE=eager bash recipe/npu/CAMP2pAFDConnector/glm_5_4/serve_ffn.sh
```

Start the FFN processes first. Once they are running, start Attention without
waiting for FFN HTTP readiness: the FFN enters its role busy loop and the
multi-pod runner checks only that the FFN process is alive. Verify the
deployment through the Attention `/health` endpoint. On the Attention node,
start:

```bash
cd /path/to/afd-plugin
MODEL_PATH=/models/GLM-5.4-OPD-w4a4-mxfp4-gptq-ceilx-r32-w4a8 \
F_HOST=<ffn-node-address> A_HOST=<attention-node-address> \
HCCL_SOCKET_IFNAME=<hcc-data-interface> DEVICES=0,1,2,3,4,5,6,7 \
MODE=eager bash recipe/npu/CAMP2pAFDConnector/glm_5_4/serve_attention.sh
```

The scripts run in the foreground and do not stop the peer automatically. Use
the same `F_API_PORT`, `A_API_PORT`, `AFD_PORT` and `SERVED_MODEL_NAME` values on
both nodes. Set `MODE=graph` on both roles to replace `--enforce-eager` with:

```text
--compilation-config {"cudagraph_capture_sizes":[8,16,32,64,128],"cudagraph_mode":"FULL_DECODE_ONLY"}
```

The graph boundary is the synchronous `FULL_DECODE_ONLY` path only. Keep the
asynchronous `enforce_eager=True` connector guard intact; enabling asynchronous
graph is not part of this recipe. DBO is not enabled by this recipe.

## Request check and cleanup

Check health, then send a text-only chat request from a host that can reach the
Attention API:

```bash
curl --fail-with-body http://<attention-node-address>:18081/health
curl --fail-with-body http://<attention-node-address>:18081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm54","messages":[{"role":"user","content":"Count from one to ten."}],"temperature":0,"max_tokens":64}'
```

A valid check requires HTTP 200, non-empty generated content, a valid finish
reason, both roles still healthy after the response, and no new error in either
role log. Send at least one prefill-plus-decode request; the full GSM8K run is
extra accuracy evidence, not a replacement for this device E2E check.

To stop this deployment, terminate the two foreground role processes (SIGTERM)
and verify both nodes have released their owned processes and NPUs. Do not kill
unrelated containers. The E2E runner performs the same role start, request,
shutdown and cleanup sequence through `tests/e2e/models/glm_5_4/`.

## Validation boundary

- The small GSM8K request check is a synchronous two-node device E2E; its
  configuration parser test is a separate host-only check and must not be
  reported as device qualification.
- Full GSM8K, eager and graph runs can be used as extra accuracy evidence once
  the Attention graph capture is observed on the current head.
- The retained multi-pod runner disables cross-node MRV2 execution-evidence
  collection. The Graph E2E therefore proves request/accuracy behavior under the
  graph launch configuration, not Graph replay by itself; device qualification
  must separately retain both A-role and F-role Graph capture/replay logs.
- The last 0.36 device results were collected on a previous AFD revision; the
  current PR head requires a fresh two-node run. Until then, this recipe
  documents the deployment and request contract, not current-head hardware
  qualification.
