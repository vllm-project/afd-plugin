# Ascend 950 registered-buffer transport on hardware

Build a 950 plugin wheel and install it with the DeepEP `AFDBuffer` owner at
`25b5153e` and its DeepJIT submodule at `65f51395`. On openEuler the owner
build needs C++20 `<format>`, the matching libstdc++ development package,
elfutils/libelf development headers and the Torch C++ ABI of the installed
wheel. Source the CANN environment in the container before running Python.

## Device and library access

Expose the assigned `/dev/davinciN` devices plus `/dev/davinci_manager`,
`/dev/hisi_hdc`, `/dev/ummu`, `/dev/ubcore` and the required
`/dev/uburma/*` endpoints. Expose the matching Ascend driver libraries and
`/etc/hixlep`. Install or mount the URMA runtime and providers at the paths
and SONAMEs resolved by the container loader. The 9582 host used
`liburma.so.0.0.3`, `liburma_common.so.0.0.1`,
`urma/liburma-udma.so` and `urma/liburma_ubagg.so.0.0.3`.
Use the host's paths and device allocation when constructing mounts.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export HCCL_OP_EXPANSION_MODE=AIV
export SOC_VERSION=950
# A directory on a persistent host volume, outside the source checkout.
run=$(mktemp -d "${AFD_RESULTS:?set AFD_RESULTS to the mounted results directory}/afd_async.XXXXXX")
export ASCEND_PROCESS_LOG_PATH="$run/plog"
export ASCEND_WORK_PATH="$run"
export ASCEND_DUMP_PATH="$run/extra-info"
mkdir -p "$ASCEND_PROCESS_LOG_PATH" "$ASCEND_DUMP_PATH"
# Copy the current branch's tests into the run directory; import the installed plugin.
git archive HEAD tests | tar -x -C "$run"
cd "$run"
python -m pytest -q tests/npu/test_afd_async_meta_dispatch.py tests/npu/test_afd_async_meta_combine.py
```

The four 950 PyTorch calls are `afd_async_dispatch_send_arch35`,
`afd_async_dispatch_recv_arch35`, `afd_async_combine_send_arch35` and
`afd_async_combine_recv_arch35`, under `torch.ops.afd_async_op_lib`.
The Meta fixtures explicitly load `afd_plugin._C_ascend` through the plugin
loader and require the 950 registered-buffer provider. They exercise the
schemas without a device or a separate AFD_ASYNC Python package.

## Communication before the first model forward

Set the visible devices for each standalone job to its allocation. The small
case runs two Attention and two FFN ranks and includes a multi-round source.
The eight-rank case uses DP2/TP2, EP4, 43 layer IDs, BF16 H=4096, K=6,
E=256 and 32 AIVs. The registered window has 4096 rows per source and the
FFN slice allocation has 16384 rows. The first step puts every source on
the same layer with the dummy gate's balanced IDs. Later steps exercise
mixed layers, empty sources/destinations and slot reuse. Each source compares
every returned BF16 element with an independent expert-weighted reference.
It also checks every defined byte of the last round's metadata at its wire
offset for INT64 expert IDs, FP32 weights, the relative token index and the mask.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
for rows in 1 65; do
  torchrun --standalone --nproc-per-node=4 --log-dir "$run/small-$rows" --tee 3 \
    tests/npu/afd_async_roundtrip.py --profile small --rows "$rows" || exit 1
done
torchrun --standalone --nproc-per-node=4 --log-dir "$run/small-cross-stream" --tee 3 \
  tests/npu/afd_async_roundtrip.py --profile small --cross-stream || exit 1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
for rows in 1 64 4096; do
  torchrun --standalone --nproc-per-node=8 --log-dir "$run/flash-$rows" --tee 3 \
    tests/npu/afd_async_roundtrip.py --profile dsv4-flash --rows "$rows" || exit 1
done
torchrun --standalone --nproc-per-node=8 --log-dir "$run/flash-cross-stream" --tee 3 \
  tests/npu/afd_async_roundtrip.py --profile dsv4-flash --cross-stream || exit 1
```

The standard cases submit two opposite inputs to the same source slot before
checking both results. The separate `--cross-stream` runs use a 32-row window
and a 65-row source capacity on both topologies. Each source dispatches 7 then
65 rows in one step and reverses the order in the next. This exercises one to
three rounds and three to one, including ledger bank reuse. The Flash model
and standard 4096-row test keep their original window.

Combine runs on a distinct stream. The source stream immediately clones each
return and drops the original before the next dispatch. The test inserts no
stream waits or host reads between transfers. Each Attention rank must log
`BF16 outputs passed` for both row orders after comparing the two snapshots
against independent weighted references with zero tolerance.

In an Attention trace, check that the single-round receive waits
on the send event on device and that the next layer can be queued without a
host status read. Expect one status read at the end of the step. The 65-row
small case exercises multiple rounds, where CombineRecv must return credit
before DispatchSend can finish.
Keep the elastic rank logs, CANN process logs, exception dump and exact wheel
together. Record the wheel SHA-256 and the loaded kernel descriptors for any
comparison of fault PCs.

### Compare Attention status handling

Use the same eight dies, software stack, Flash checkpoint, prompts, batch
sizes, warmup and repetitions for three eager 4A4F decode runs. Disable DBO
and CAM V2, keep the standard 4096-row window and record each wheel's commit.

| Revision | Status handling |
| --- | --- |
| `1bbbb35b` (parent of #743 on the target branch) | Host checks at every layer |
| `9e21af67` (#743 as merged) | Slot-reuse and single-round receive guards, one batched host check |
| This revision | Single-round receive guard and one batched host check |

Verify output tokens first. Capture matching steady-state decode steps with
`AFD_NPU_ATTENTION_PROFILER_ENABLE=1` and set
`AFD_NPU_ATTENTION_PROFILER_SKIP_FIRST` to skip startup and warmup. Use a
separate `AFD_NPU_ATTENTION_PROFILER_DIR` for each run. Compare host gaps
around CombineRecv, device time for the guard comparison, reduction and
masked fill, and CombineRecv kernel duration separately. Measure total step
latency with profiling disabled. Compare the last two runs to isolate the
slot-reuse guard. With 43 single-round transfers, expect 42 fewer guard
invocations and 43 remaining checks before CombineRecv.

Before removing the receive guard, run a separate 950 TP2 failure case.
Reject a single-round send on just one Attention rank before it publishes
its ledger. Record elapsed time to error and exit on every rank, verify
that the source reports the original send error, and confirm that the next
step cannot reuse the slot. Require all ranks to release their registered
buffers and HCCL groups and exit within the configured shutdown grace
period. Record any timeout or forced termination as a failure.

### DeepEP reference pipeline

To run the pinned independent CAM pipeline against the plugin, adapt the
entry points in a temporary copy. It selects the plugin extension and
translates its four call names. DeepEP still owns the buffers and scheduler.

```bash
ref=$(mktemp -d "$run/reference.XXXXXX")
git -C "$DEEPEP_SOURCE" archive 25b5153eb2549107c13c8d462e325ac28cea8dea tests/afd | tar -x -C "$ref"
sed -E -i -f "$run/tests/npu/afd_async_reference.sed" "$ref/tests/afd/run_pipeline_cam.py"
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4 \
  --log-dir "$run/reference-ranks" --tee 3 "$ref/tests/afd/run_pipeline_cam.py" \
  --ffn-transaction --local-comm-rounds --hidden 7168 --topk 2 --experts 8 \
  --batch 64 --window 64 --backend-max-rows 4096 --routes balanced --weights nonunit
```

The reference script pins H=7168 for local rounds. Use `afd_async_roundtrip.py`
for the model's H=4096 geometry.

## Recorded transport coverage

The linked 0.34 board report records HCCL at two and eight ranks and three-step BF16 roundtrips at 1/65 rows (2A2F) and 1/64/4096 rows (4A4F). It identifies the tested fork build and its CANN environment.
[Ascend 950 board evidence](https://github.com/GuangyuZhu04/afd-plugin/tree/a86faab99a4ba46537501b45d2131d79ff8b6d3f/docs/testing/ascend950_umdk_flash_v034_sas_fix_20261130)
