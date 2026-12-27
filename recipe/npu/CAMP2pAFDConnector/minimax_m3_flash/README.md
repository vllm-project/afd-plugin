# MiniMax-M3.1-Flash on Ascend A5 with synchronous CAMP2P

This recipe starts a paired `CAMP2pAFDConnector` deployment on one A5 node
using 4A4F: Attention DP4/TP1 on devices 0-3 and FFN DP4/TP1 on devices 4-7.
The gate and shared experts stay on FFN, transport mode is 0, and both roles
enable expert parallelism. DBO/ubatching is not supported by this adapter and
must remain off.

Use vLLM 0.34.0, vLLM-Ascend `7dcdb690`, and a MiniMax-M3.1-Flash checkpoint
with a compatible quantization description. Install the Ascend AFD operators
and follow the [CAMP2P connector guide](../../../../docs/npu/CAM_P2P_CONNECTOR_USER_GUIDE.md)
for the rendezvous and HCCL prerequisites. The
[MiniMax runbook](../../../../docs/npu/MINIMAX_M3_AFD_TEST_CHECKLIST.md) keeps
the TP2 diagnostic recipes separate from this TP1 deployment.

In both Bash terminals, set the checkpoint path and choose the execution mode:

```bash
export MODEL_PATH=/path/to/MiniMax-M3.1-Flash
export SERVED_MODEL_NAME=MiniMax-M3.1-Flash
export HOST=127.0.0.1
export AFD_PORT=6239
export MODE=${MODE:-graph}   # graph or eager

export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector,ascend_service_profiling,afd
export HCCL_BUFFSIZE=2048
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

common=(
  --trust-remote-code
  --served-model-name "$SERVED_MODEL_NAME"
  --host "$HOST"
  --max-model-len 9216
  --gpu-memory-utilization 0.90
  --block-size 128
  --max-num-seqs 16
  --max-num-batched-tokens 3072
  --enable-expert-parallel
)

# --language-model-only is required for VL checkpoints and is not passed for
# text-only checkpoints.
language_args=()
if grep -q '"vision_config"' "$MODEL_PATH/config.json"; then
  language_args+=(--language-model-only)
fi

if [[ "$MODE" == "graph" ]]; then
  exec_args=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[16]}')
else
  exec_args=(--enforce-eager)
fi

afd=$(printf '{"afd":{"role":"ROLE","connector":"CAMP2pAFDConnector","host":"%s","port":%s,"num_attention_ranks":4,"num_ffn_ranks":4,"compute_gate_on_attention":false,"connector_extra_config":{"quant_mode":0}}}' "$HOST" "$AFD_PORT")
```

Start FFN in the first terminal:

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 vllm serve "$MODEL_PATH" \
  "${common[@]}" "${language_args[@]}" "${exec_args[@]}" \
  --port 18001 --data-parallel-size 4 --tensor-parallel-size 1 \
  --additional-config "${afd/ROLE/ffn}"
```

Start Attention in the second terminal after FFN has launched:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 vllm serve "$MODEL_PATH" \
  "${common[@]}" "${language_args[@]}" "${exec_args[@]}" \
  --port 18000 --data-parallel-size 4 --tensor-parallel-size 1 \
  --additional-config "${afd/ROLE/attention}"
```

The two roles use the same `num_attention_ranks`, `num_ffn_ranks`, checkpoint,
execution mode, and AFD rendezvous settings. Do not add `--enable-dbo` or
`--ubatch-size`; MiniMax-M3 rejects DBO/ubatching during admission and model
construction.

Once Attention is ready, send a text request to its API:

```bash
curl -fsS http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"MiniMax-M3.1-Flash","messages":[{"role":"user","content":"1+1=?"}],"max_tokens":64,"temperature":0}'
```

For VL checkpoints, the same command uses `--language-model-only` and the text
path only; the vision tower is not loaded or executed. Current-revision
device qualification is tracked by the
[MiniMax E2E cases](../../../../tests/e2e/models/minimax_m3/test_sync_camp2p_npu.py);
historical A5 numbers retain their original build scope and do not qualify this
recipe's kernel or checkpoint changes.
