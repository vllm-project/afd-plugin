# CAM V2 on a single-host Layer 0 mesh

The default Ascend 950 CAM V2 build targets Layer 1. Keep the default for
multi-host deployments. Use the opt-in below only for direct UB links with
a verified endpoint map. No changes to the vLLM checkout are required.

## Build and start

Set `AFD_CAM_V2_ENABLE=1` and `AFD_CAM_V2_MESH=1` **before** building both the
Ascend extension and the V2 operator vendor. Use fresh build directories when
changing transport. Do not mix a Layer 1 vendor with a Layer 0 owner.
Export the same mesh flag in all workers. To return to Layer 1, unset both
mesh variables and use the default extension and vendor.

Direct transport supports one execution group, compact PA/DA role masks
and up to four Attention and four FFN wire ranks. Wire rank must match the
physical NPU ID. Supply `AFD_CAM_V2_MESH_ROUTES` as a JSON object. Each
directed key `"src-dst"` maps to four strings in order:

1. Local UB EID (32 hexadecimal characters).
2. Remote UB EID (32 hexadecimal characters).
3. Layer 0 network instance ID.
4. Plane ID.

Use the machine's verified, direct port pairs. Include both directions
of every active Attention–FFN link, with the two EIDs swapped and the same
instance and plane. Never infer an EID from a rank. The owner checks the
remote descriptor against the configured peer before creating channels.

Each peer uses 64 queue entries. A uses the FFN ordinal as the page index.
F uses the original source slot, even when the role mask has holes. A lane
publishes each active peer's writes on its own queue and drains them before
signalling completion. External FFN implementations must use the same
per-peer queue layout for their return kernels.

## Single-host smoke test

Use eight allocated NPUs on one host with the matching environment and
the normal CAM V2 operator paths configured. From the repository root:

```bash
export AFD_CAM_V2_MESH=1
export AFD_CAM_V2_MESH_ROUTES="$(cat "$ROUTE_FILE")"
export AFD_FIXTURE_STORE_PORT=29717
torchrun --standalone --nproc-per-node=8 \
  tests/e2e/operators/cam_v2_transport_session.py \
  --transport flash41 --dispatch-dtype bf16 --attention-ranks 4 \
  --attention-topology mixed --num-pa-dps 2 --dp-width 1 \
  --mixed-cross-ffn --check-attention-step --steps 2
```

The test checks the queue handles and per-peer SQ/CQ state, routes each
token to all four FFN ranks and checks the returned payload. This is a
transport test. It does not run model inference or measure token latency.
