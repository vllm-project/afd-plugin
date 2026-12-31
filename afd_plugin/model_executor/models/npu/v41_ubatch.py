# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Eager V4.1 DBO. Slice scheduler requests before applying the PCP layout."""

# Adapted from #697 (93e74b5d) for the CAM V2 language_model wrapper.
import os
from contextlib import ExitStack
from contextvars import Context
from copy import copy
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, override_forward_context
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.gpu import ubatch_utils
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.ubatch_utils import UBatchSlice
from vllm.v1.worker.ubatching import dbo_maybe_run_recv_hook, dbo_yield
from vllm_ascend.ascend_forward_context import get_mrv2_in_profile_run
from vllm_ascend.ops.rope_dsv4 import get_cos_and_sin_dsa
from vllm_ascend.worker.v2.attn_utils import (
    build_attn_state,
    initialize_kernel_block_table_buffers,
)
from vllm_ascend.worker.v2.pcp_manager import AscendPCPManager
from vllm_ascend.worker.v2.utils import prepare_v41_source_rope

from afd_plugin.compat.npu.forward_context import set_afd_parent_rows
from afd_plugin.compat.patches.npu.mrv2_ubatching import use_npu_input_batch_slicing
from afd_plugin.model_executor.models.npu.v41_microbatch import (
    engram_stage_views,
    validate_engram_slices,
)
from afd_plugin.model_executor.models.npu.v41_pd_graph import (
    V41PDDecodeStage,
    eligible_pd_decode,
    enable_pd_graphs,
)
from afd_plugin.model_executor.models.npu.v41_threads import V41StageThreads
from afd_plugin.v1.worker.npu.ubatch_runner import NPUUBatchRunner


class _StagePCP(AscendPCPManager):
    def build_attention_context(self, *args, **kwargs):
        ctx = super().build_attention_context(*args, **kwargs)
        # BlockTables.gather_block_tables reuses its global destination on the
        # next call. Local tables and slot mappings already belong to this PCP manager.
        return replace(
            ctx, global_block_tables=tuple(t.clone() for t in ctx.global_block_tables)
        )


def _empty_replay(
    model, layers, hidden, pre_mix, positions, ids, *, use_dbo: bool = True
):
    if layers.write_batch_kv is not None:
        layers.write_batch_kv(hidden, pre_mix, positions, ids)
    # Only a globally empty PCP stage reaches this path. No source advances
    # its sequence. Preserve the peer receive before handing back the window.
    for _ in range(model.decoder_replay_start, model.end_layer):
        if use_dbo:
            dbo_maybe_run_recv_hook()
            dbo_yield()
    return (
        torch.zeros_like(hidden),
        torch.zeros_like(pre_mix),
        *(
            hidden.new_zeros((positions.shape[0], hidden.shape[-1]))
            for i in model.aux_hidden_state_layers
            if model.decoder_replay_start <= i < model.end_layer
        ),
    )


class DeepseekV41UBatchRunner(NPUUBatchRunner):
    def __init__(self, *args, timeout_s: float, **kwargs):
        super().__init__(*args, timeout_s=timeout_s, **kwargs)
        self._stages_cpu = V41StageThreads(timeout_s) if self._uses_dbo else None
        self._ordered_submit = None
        self._single_decode = False
        if enable_pd_graphs(self.vllm_config):
            spec = self.vllm_config.speculative_config
            self._verify_width = 1 if spec is None else 1 + spec.num_speculative_tokens
            self._decode_stages = tuple(
                V41PDDecodeStage(i, self._verify_width)
                for i in range(self.num_ubatches)
            )
            if os.getenv("AFD_V41_P27_ORDERED_SUBMIT") == "1":
                self._single_decode = os.getenv("AFD_V41_PD_SINGLE_SUBMIT") == "1"
                # Optional dependency confined to the opted-in DA worker.
                from afd_plugin.v1.worker.npu.ordered_submit import OrderedSubmit

                self._ordered_submit = OrderedSubmit(
                    self.vllm_config,
                    pair_dispatch=os.getenv("AFD_V41_P27_PAIR_DISPATCH") == "1",
                )

    def _init_stages(self):
        parent = self.model_state
        model = parent.model.language_model.model
        self.stages = []
        self.layer_maps = []
        for idx, groups in enumerate(self.stage_attn_groups):
            # Cache binding finalizes the stride after the stage groups are cloned.
            for cache_group, source_group in zip(groups, self.attn_groups, strict=True):
                for group, source in zip(cache_group, source_group, strict=True):
                    group.kernel_block_stride = source.kernel_block_stride
            prepare_v41_source_rope(SimpleNamespace(attn_groups=groups))
            stage = copy(parent)
            # Complete metadata preparation before launching either stage.
            stage.device_metadata = None
            for name in ("_replay_start", "_global_replay_start"):
                buffer = getattr(parent, name)
                setattr(
                    stage,
                    name,
                    CpuGpuBuffer(
                        buffer.gpu.shape[0],
                        dtype=torch.int32,
                        device=self.device,
                        pin_memory=False,
                    ),
                )
            pcp = parent.pcp_manager
            if pcp is not None:
                initialize_kernel_block_table_buffers(
                    (group for cache_group in groups for group in cache_group),
                    pcp.max_num_local_reqs + 1,
                    [table.gpu.shape[1] for table in pcp._block_tables.block_tables],
                )
                stage.pcp_manager = _StagePCP(
                    pcp.pcp_world_size,
                    pcp.pcp_rank,
                    self.device,
                    pcp.shard_decode_requests,
                    parent.max_num_reqs,
                    parent.max_num_tokens,
                    pcp._block_tables,
                )
                stage.pcp_manager.set_runner_state(
                    self.vllm_config, self.kv_cache_config, pcp.global_input_buffers
                )

            mapping = {}
            replacements = {}
            if idx:
                shared = copy(model.shared_attention_state)
                for name, buffer in vars(shared).items():
                    if isinstance(buffer, torch.Tensor):
                        replacements[id(buffer)] = torch.empty_like(buffer)
                        setattr(shared, name, replacements[id(buffer)])
                for layer in model.layers:
                    attn = copy(layer.self_attn)
                    attn.shared_state = shared
                    mapping[attn.v41_layer_name] = attn
            if parent.decoder_replay_state is not None:
                layers = copy(model.decoder_replay_layers)
                layers.row_buffers = [
                    replacements.get(id(buf), buf) for buf in layers.row_buffers
                ]
                stage.decoder_replay_state = type(parent.decoder_replay_state)(
                    self.vllm_config, layers, self.device
                )
                stage.decoder_replay_state.keeps_rows = (
                    parent.decoder_replay_state.keeps_rows
                )
                mapping[model.decoder_replay_layer_name] = layers
            self.layer_maps.append(mapping)
            self.stages.append(stage)

    def prepare(
        self,
        input_batch,
        block_tables,
        slot_mappings,
        batch_desc,
        dp_sync_state=None,
        for_capture=False,
    ):
        if not hasattr(self, "stages"):
            self._init_stages()
        parent = self.model_state
        pcp = parent.pcp_manager
        has_layout = pcp is not None and not input_batch.is_dummy
        global_batch = pcp.global_batch if has_layout else input_batch
        parent_rows = global_batch.num_tokens_after_padding
        # Match vLLM's verification split. Odd request counts must not put
        # half of a uniform draft query in the other target microbatch.
        uniform = (
            batch_desc.uniform_token_count
            if dp_sync_state is None or batch_desc.cg_mode == CUDAGraphMode.FULL
            else dp_sync_state.uniform_token_count
        )
        parent._cg_mode = batch_desc.cg_mode
        parent.pcp_context = (
            pcp.build_attention_context(input_batch, block_tables, slot_mappings)
            if pcp
            else None
        )
        starts = None
        if parent.decoder_replay_state is not None and not input_batch.is_dummy:
            starts = parent.decoder_replay_state.stage_replay_starts(global_batch)

        graph_step = (
            bool(self._decode_stages)
            and pcp is None
            and not for_capture
            and batch_desc.cg_mode == CUDAGraphMode.NONE
            and parent.decoder_replay_state is None
            and not get_mrv2_in_profile_run()
            and eligible_pd_decode(
                global_batch, self._verify_width, single=self._single_decode
            )
        )
        # Block tables are request-indexed. Slot mappings and Engram rows
        # are token-indexed, including all verifier inputs in their original order.
        stages = self.stages
        if graph_step and self._single_decode:
            slices = [
                UBatchSlice(slice(0, global_batch.num_reqs), slice(0, parent_rows))
            ]
            stages = stages[:1]
        else:
            if graph_step and global_batch.num_tokens != global_batch.num_reqs:
                # Local CAM windows do not require equal splits across ranks.
                uniform = self._verify_width
            slices = ubatch_utils.create_ubatch_slices(
                global_batch, self.num_ubatches, uniform
            )
        local_batches, packed, metadata, mappings, restore = [], [], [], [], []
        self.engram_indices = []
        offset = 0
        for i, (part, stage) in enumerate(zip(slices, stages, strict=True)):
            with use_npu_input_batch_slicing():
                batch = ubatch_utils._slice_input_batch(
                    global_batch,
                    part,
                    self.ubatch_query_start_loc[i],
                    self.ubatch_seq_lens[i],
                )
            n = batch.num_reqs
            batch.max_query_len = int(batch.num_scheduled_tokens.max(initial=0))
            batch.num_computed_tokens_np = (
                batch.seq_lens_np[:n] - batch.num_scheduled_tokens[:n]
            )
            batch.num_computed_prefill_tokens_np = np.minimum(
                batch.num_computed_tokens_np, batch.prefill_len_np[:n]
            )
            batch.attn_state = build_attn_state(
                self.vllm_config,
                batch.seq_lens_np,
                n,
                batch.num_scheduled_tokens,
                batch.num_scheduled_tokens,
                self.kv_cache_config,
            )
            if has_layout:
                batch = stage.pcp_manager.partition_batch(batch, batch_desc)
                tables, slots = stage.pcp_manager.prepare_attn(batch)
                self.engram_indices.append(
                    stage.pcp_manager._local_gather_idx + part.token_slice.start
                )
                restore.append(stage.pcp_manager._hidden_restore_idx)
            else:
                # Decode graphs copy persistent parent views into private stage
                # buffers in _prepare_attn. The eager builder mutates its tables.
                tables = tuple(t[part.request_slice] for t in block_tables)
                if not graph_step:
                    tables = tuple(table.clone() for table in tables)
                if pcp is None:
                    slots = slot_mappings[:, part.token_slice]
                else:
                    slots = slot_mappings.reshape(len(tables), pcp.pcp_world_size, -1)[
                        :, :, part.token_slice
                    ].reshape(len(tables), -1)
            if stage.decoder_replay_state is not None:
                stage.decoder_replay_state.parent_starts = starts
            if graph_step:
                self._decode_pair = True
                try:
                    meta = self._prepare_decode_child(
                        batch,
                        batch_desc.cg_mode,
                        tables,
                        slots,
                        self.stage_attn_groups[i],
                        self.kv_cache_config,
                        ubatch_idx=i,
                    )
                finally:
                    self._decode_pair = False
            else:
                meta = stage.prepare_attn(
                    batch,
                    batch_desc.cg_mode,
                    tables,
                    slots,
                    self.stage_attn_groups[i],
                    self.kv_cache_config,
                )
            # CP builders own separate RoPE buffers. Native PCP1 decode otherwise
            # points both stages at the last stage's process-wide RoPE workspace.
            if pcp is None and not graph_step and meta is not None:
                rope = None
                for entry in meta.values():
                    if entry.cos is not None and entry.num_prefills == 0:
                        if rope is None:
                            rope = get_cos_and_sin_dsa(batch.positions, use_cache=False)
                        entry.cos, entry.sin = rope
            width = batch.num_tokens_after_padding
            packed.append(
                UBatchSlice(part.request_slice, slice(offset, offset + width))
            )
            offset += width
            local_batches.append(batch)
            metadata.append(meta)
            mappings.append(build_slot_mappings_by_layer(slots, self.kv_cache_config))

        contexts = self._make_forward_contexts(
            packed, metadata, mappings, [b.is_padding for b in local_batches]
        )
        for i, (ctx, batch, stage) in enumerate(
            zip(contexts, local_batches, stages, strict=True)
        ):
            ctx.additional_kwargs["afd_valid_rows"] = batch.num_tokens
            if graph_step:
                graphs = self._decode_stages[i]
                if graphs.metadata is not None and ctx.attn_metadata is graphs.metadata:
                    ctx.additional_kwargs["afd_v41_decode_stage"] = graphs
            ctx.no_compile_layers = {**ctx.no_compile_layers, **self.layer_maps[i]}
            replay = stage.decoder_replay_state
            if replay is not None and replay.empty_tail:
                model = parent.model.language_model.model
                ctx.no_compile_layers[model.decoder_replay_layer_name] = partial(
                    _empty_replay,
                    model,
                    replay.layers,
                    use_dbo=getattr(self, "_uses_dbo", True),
                )
        # PCP changes each child's local execution width. Gate and mHC still
        # consult the unsplit parent extent; PCP>1 remains disabled by policy.
        set_afd_parent_rows(contexts, parent_rows)

        self.local_batches = local_batches
        self.sampling_restore = None
        if has_layout:
            # Sampling gathers rank-major [stage0, stage1] once. Translate each
            # stage's native restore indices to that stride, preserving global order.
            self.sampling_restore = torch.cat(
                [
                    idx // part.num_tokens * offset
                    + part.token_slice.start
                    + idx % part.num_tokens
                    for part, idx in zip(packed, restore, strict=True)
                ]
            )
        prepared = ubatch_utils.UBatchState(packed, contexts)
        self._prepared_state = prepared
        return prepared

    def begin_capturable_run(
        self, model, model_inputs, ubatch_state, for_capture=False
    ):
        if for_capture or not self._uses_dbo:
            return self._begin_stages(model, model_inputs, ubatch_state, for_capture)
        # The parent installs its scoped finish callback at the end of begin.
        # Shutdown must see either that complete step or a fully drained runner.
        workers = self._stages_cpu
        assert workers is not None
        with workers.lifecycle:
            if self._pending_finish is not None:
                raise RuntimeError("The preceding DBO step is still pending")
            workers.check_open()
            pending = self._begin_stages(model, model_inputs, ubatch_state, for_capture)

        def finish():
            with workers.lifecycle:
                if self._pending_finish is not pending:
                    raise RuntimeError("DBO step is not pending")
                return pending()

        return finish

    def abort_pending_run(self) -> None:
        # Upstream abort invokes the pending finish. Cancel parked stages before
        # releasing them. An already running pair drains before device teardown.
        if self._stages_cpu is None:
            self._serial_run_id = getattr(self, "_serial_run_id", 0) + 1
            self._pending_finish = None
            stack = getattr(self, "_pending_exit_stack", None)
            self._pending_exit_stack = None
            if stack is not None:
                stack.close()
            return
        if self._pending_finish is None:
            return
        self._stages_cpu.abort(super().abort_pending_run)

    def shutdown(self) -> None:
        if self._stages_cpu is None:
            self.abort_pending_run()
            return
        self._stages_cpu.stop(super().abort_pending_run)

    # vLLM 62d4bc3c, vllm/v1/worker/gpu/ubatch_utils.py::begin_capturable_run.
    # Keep the eager Attention stage threads across steps to reuse host tiling. Keep
    # context creation, stream handoff, input slicing and output merge per step.
    def _begin_ubatch_execution(self, model, model_inputs, ubatch_state, for_capture):
        # ### PATCH START: only the V4.1 eager runner reuses its stage threads.
        if for_capture:
            return super()._begin_ubatch_execution(
                model, model_inputs, ubatch_state, for_capture
            )
        if not self._uses_dbo:
            used = False
            run_id = getattr(self, "_serial_run_id", 0) + 1
            self._serial_run_id = run_id

            def finish_serial():
                nonlocal used
                if (
                    used
                    or self._pending_finish is None
                    or getattr(self, "_serial_run_id", 0) != run_id
                ):
                    raise RuntimeError("DBO step is not pending")
                used = True
                self._serial_run_id = run_id + 1
                self._pending_finish = None
                outputs = []
                for part, ctx in zip(
                    ubatch_state.slices, ubatch_state.forward_contexts, strict=True
                ):
                    values = ubatch_utils.slice_model_inputs(
                        model_inputs, part.token_slice
                    )
                    with override_forward_context(ctx):
                        outputs.append(model(**values))
                return ubatch_utils.merge_ubatch_outputs(outputs)

            self._pending_finish = finish_serial
            return finish_serial
        workers = self._stages_cpu
        assert workers is not None
        slices = ubatch_state.slices
        contexts = ubatch_utils.make_ubatch_contexts(
            num_micro_batches=self.num_ubatches,
            comm_stream=self.comm_stream,
            compute_stream=ubatch_utils.current_stream(),
            forward_contexts=ubatch_state.forward_contexts,
            ready_barrier=self.ready_barrier,
            token_offsets=[part.token_slice.start for part in slices],
        )
        inputs = [
            ubatch_utils.slice_model_inputs(model_inputs, part.token_slice)
            for part in slices
        ]

        @torch.inference_mode()
        def run_stage(ctx, values):
            torch.accelerator.set_device_index(self.device.index)
            with ctx:
                if not workers.cancelled:
                    return model(**values)
            return None

        stack = ExitStack()
        try:
            stack.enter_context(override_forward_context(None))
            stack.enter_context(self.sm_control)
            release = workers.park(contexts, run_stage, inputs)
        except BaseException:
            stack.close()
            raise

        def finish():
            try:
                outputs = release()
            finally:
                self._pending_finish = None
                stack.close()
            if workers.cancelled:
                return None
            try:
                return ubatch_utils.merge_ubatch_outputs(outputs)
            except BaseException:
                workers.close()
                raise

        return finish
        # ### PATCH END: only the V4.1 eager runner reuses its stage threads.

    def _begin_stages(self, model, model_inputs, ubatch_state, for_capture):
        parent = self.model_state
        inputs = dict(model_inputs)
        if self.engram_indices:
            indices = torch.cat(self.engram_indices)
            if parent._engram_inputs is not None:
                parent._engram_inputs.update(
                    token_indices=indices, padded_tokens=indices.numel()
                )
            inputs["input_ids"] = torch.cat([b.input_ids for b in self.local_batches])
            inputs["positions"] = torch.cat([b.positions for b in self.local_batches])
            if inputs.get("inputs_embeds") is not None:
                embeds = parent.pcp_manager.restore_hidden_states(
                    inputs["inputs_embeds"]
                )
                inputs["inputs_embeds"] = embeds.index_select(0, indices)
            parent.pcp_manager._hidden_restore_idx = self.sampling_restore
        # Hash against contiguous parent requests and their lookback once. Slice
        # the published buffers as views, retaining the producer's per-layer events.
        slices = ubatch_state.slices
        pending = parent._engram_inputs
        single = len(slices) == 1 and self._single_decode and not for_capture
        if single:
            span = slices[0].token_slice
            if (
                pending is None
                or span != slice(0, pending["padded_tokens"])
                or len(self.local_batches) != 1
                or slices[0].request_slice != slice(0, self.local_batches[0].num_reqs)
                or self.local_batches[0].num_tokens != pending["padded_tokens"]
            ):
                raise RuntimeError("Single DA needs complete unpadded Engram rows")
        elif pending is not None:
            validate_engram_slices(slices, pending["padded_tokens"])
        inputs.update(parent.prepare_engram())
        # Dummy runs can publish primed buffers without a pending parent lookup.
        views = None
        if "engram_lookups" in inputs:
            producer = {k: v for k, v in inputs.items() if k.startswith("engram_")}
            views = engram_stage_views(producer, slices)
        elif pending is not None:
            raise RuntimeError("V4.1 parent did not publish Engram lookups")

        if self._decode_stages and views is not None and not for_capture:
            for ctx, part, view in zip(
                ubatch_state.forward_contexts, slices, views, strict=True
            ):
                graphs = ctx.additional_kwargs.get("afd_v41_decode_stage")
                if graphs is not None:
                    view["input_ids"] = graphs.bind_token_ids(
                        inputs["input_ids"][part.token_slice]
                    )
            submit = self._ordered_submit
            if submit is not None and (
                single or submit.admits(ubatch_state, self._decode_stages)
            ):
                # Run synchronously under the V4.1 lifecycle lock. Never leave
                # suspended continuations or a receive hook across begin/finish.
                workers = self._stages_cpu
                assert workers is not None

                def finish_ordered():
                    self._pending_finish = None
                    if workers.cancelled:
                        return None
                    try:
                        run = submit.run_single if single else submit.run
                        return Context().run(
                            run, self, model, inputs, ubatch_state, views
                        )
                    except BaseException:
                        workers.close()
                        raise

                self._pending_finish = finish_ordered
                return finish_ordered

        if single:
            raise RuntimeError("Single DA requires a live parent lookup and submitter")

        def forward(**kwargs):
            if views is not None:
                kwargs.update(views[get_forward_context().ubatch_idx])
            return model(**kwargs)

        return super().begin_capturable_run(forward, inputs, ubatch_state, for_capture)
