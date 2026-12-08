#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# DeepSeek-V2-Lite (BF16) on DeepEPM2NAFDConnector, 2P1A1F prefill/decode
# disaggregation with FULL_DECODE_ONLY CUDA graphs and DBO on the decode side:
# two prefill servers (NIXL KV producers, no AFD), one decode Attention rank
# (the NIXL KV consumer) and one FFN rank, behind vLLM's NIXL proxy. The FFN
# runs on the standalone FFN service (FFN_LAUNCH=faas, the default) or as
# `vllm serve` (FFN_LAUNCH=worker). The settings match the P2pNcclAFDConnector
# recipe of the same name. See this folder's README.

MODEL_PATH=${MODEL_PATH:-/path/model_weights/DeepSeek-V2-Lite}
FFN_LAUNCH=${FFN_LAUNCH:-faas}
export VLLM_USE_V2_MODEL_RUNNER=1
# Resolve this script's directory so the proxy is found regardless of the
# caller's CWD.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# NIXL transport tuning shared by every PD participant (prefill + decode).
export UCX_TLS=cuda_ipc,cuda_copy,tcp
# vLLM's native NixlConnector runs a per-engine ZMQ "side channel" for the
# metadata handshake. Every instance on this host must bind a DISTINCT side
# channel port; the prefiller returns its own host+port in kv_transfer_params
# so the decoder knows where to pull the KV from. The effective port is
# VLLM_NIXL_SIDE_CHANNEL_PORT + data_parallel_index, so with DP=1 each process
# just uses the value below verbatim.
export VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1

# AFD rendezvous of the decode Attention and FFN ranks. The FFN service's
# torchrun (FFN-only) world meets on the next port.
AFD_PORT=6269
afd_json() {
    cat <<JSON
{"afd": {"role": "$1", "connector": "DeepEPM2NAFDConnector", "host": "127.0.0.1",
 "port": ${AFD_PORT}, "num_attention_ranks": 1, "num_ffn_ranks": 1,
 "compute_gate_on_attention": true, "afd_process_group_timeout_s": 3600}}
JSON
}
# Engine flags of both decode roles. Attention routes the tokens, so both
# roles skip the expert weights they don't own; DBO must match on both roles.
# The roles can finish loading minutes apart on a host whose kernel caches are
# cold, hence the 3600 s timeouts.
DECODE_ARGS=(--data-parallel-size 1 --tensor-parallel-size 1
             --enable-expert-parallel --enable-ep-weight-filter
             --max-num-seqs 64 --max-num-batched-tokens 64
             --enable-dbo --dbo-decode-token-threshold 2 --dbo-prefill-token-threshold 12
             --max-cudagraph-capture-size 64
             --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [64]}'
             --cpu-distributed-timeout-seconds 3600 --trust-remote-code)

# ----- Decode FFN (GPU3) -----
# The FFN carries no KV cache and is NOT a NIXL consumer: it is driven only
# through the AFD connector, never over HTTP. The service serves /status,
# /ready and /health on 127.0.0.1:18304; to stop it cleanly, POST /stop there
# before stopping Attention.
case $FFN_LAUNCH in
    faas) FFN_CMD=(torchrun --nproc-per-node=1 --nnodes=1 --master-addr=127.0.0.1
                   --master-port=$((AFD_PORT + 1))
                   -m afd_plugin.ffn_faas serve "$MODEL_PATH" --backend gpu-deepep-m2n
                   --additional-config "$(afd_json ffn)" "${DECODE_ARGS[@]}"
                   --status-host 127.0.0.1 --status-port 18304) ;;
    worker) FFN_CMD=(vllm serve "$MODEL_PATH" --additional-config "$(afd_json ffn)"
                     "${DECODE_ARGS[@]}" --host 127.0.0.1 --port 18304) ;;
    *) echo "FFN_LAUNCH must be faas or worker, got '$FFN_LAUNCH'" >&2; exit 1 ;;
esac

# ----- Prefill producers (senders, GPU0 and GPU1, HTTP 18301 and 18302,
# side channels 5601 and 5602) -----
for i in 0 1; do
    VLLM_NIXL_SIDE_CHANNEL_PORT=$((5601 + i)) VLLM_ENABLE_V1_MULTIPROCESSING=1 \
    CUDA_VISIBLE_DEVICES=$i vllm serve "$MODEL_PATH" \
        --host 127.0.0.1 \
        --port $((18301 + i)) \
        --tensor-parallel-size 1 \
        --data-parallel-size 1 \
        --enable-expert-parallel \
        --enforce-eager \
        --max-num-seqs 64 \
        --max-num-batched-tokens 64 \
        --max-model-len 8192 \
        --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}' \
        > "afd_prefill$i.log" 2>&1 &
done

CUDA_VISIBLE_DEVICES=3 "${FFN_CMD[@]}" > ffn.log 2>&1 &

# ----- Decode Attention (receiver, GPU2, HTTP 18303, side channel 5603) -----
# Only the Attention rank holds KV cache, so it is the sole NIXL consumer: it
# pulls the prompt KV from whichever prefiller produced it. Its shutdown
# timeout keeps its workers alive while a stopping FFN service releases the
# DeepEP lanes they share.
VLLM_NIXL_SIDE_CHANNEL_PORT=5603 \
CUDA_VISIBLE_DEVICES=2 vllm serve "$MODEL_PATH" \
    --additional-config "$(afd_json attention)" \
    "${DECODE_ARGS[@]}" \
    --shutdown-timeout 10 \
    --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' \
    --host 127.0.0.1 \
    --port 18303 > attn.log 2>&1 &

# ----- Disaggregation proxy (client-facing endpoint, HTTP 18305) -----
# vLLM-native NIXL load-balance proxy. For each request it prefills on a
# prefiller (do_remote_decode), reads back the prefiller's NIXL handshake
# metadata (remote_engine_id / remote_block_ids / remote_host / remote_port) in
# kv_transfer_params, then hands it to the decoder with do_remote_prefill so the
# decoder pulls the KV. Send benchmark/client traffic to 18305, NOT to 18303.
# Wait for the prefill and Attention servers to print "Application startup
# complete" before this proxy starts accepting traffic.
python3 "$SCRIPT_DIR/../../../../../tools/proxy_server.py" \
    --host 127.0.0.1 \
    --port 18305 \
    --prefiller-hosts 127.0.0.1 127.0.0.1 \
    --prefiller-ports 18301 18302 \
    --decoder-hosts 127.0.0.1 \
    --decoder-ports 18303 \
    > proxy.log 2>&1
wait
