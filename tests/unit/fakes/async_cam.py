# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host recording boundary for CAM native messages; no device simulation."""

import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from inspect import Parameter, Signature
from threading import local
from time import monotonic
from types import SimpleNamespace

from afd_plugin.config import AFDConfig
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import FFNGraphPlan
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_window import HCCLWindow
from tests.unit.fakes.async_cam_startup import MemoryStore


class _FakeTensor:
    def __init__(self, shape, *, dtype="bf16", device="npu:0"):
        self.shape = (shape,) if isinstance(shape, int) else tuple(shape)
        self.dtype = dtype
        self.device = device
        self.pinned = False

    def to(self, *, dtype):
        self.dtype = dtype
        return self

    def contiguous(self):
        return self

    def new_zeros(self, shape):
        return _FakeTensor(shape, dtype=self.dtype, device=self.device)

    def new_empty(self, shape):
        return _FakeTensor(shape, dtype=self.dtype, device=self.device)


class FakePullState(_FakeTensor):
    """Host status words at the native tensor boundary; no device execution."""

    def __init__(self):
        super().__init__((128,), dtype="fp16")
        self.words = {32: -1}

    def view(self, dtype):
        return self

    def __getitem__(self, index):
        if isinstance(index, slice):

            def copy(source, *, non_blocking):
                assert source.pinned and source.dtype == "int64" and non_blocking
                assert index.stop == index.start + 1
                self.words[index.start] = 1

            return SimpleNamespace(copy_=copy)
        return SimpleNamespace(
            item=lambda: self.words.get(index, 0),
            fill_=lambda value: self.words.__setitem__(index, value),
        )


class _FakeCamOps:
    def __init__(self):
        self.calls = []

    def _record(self, name, fields, args, kwargs):
        # Native schema binding accepts either positional or named arguments.
        signature = Signature(
            [
                Parameter(field, Parameter.POSITIONAL_OR_KEYWORD)
                for field in fields.split()
            ]
        )
        values = tuple(signature.bind(*args, **kwargs).arguments.values())
        self.calls.append((name, values))
        return values

    def afd_mega_pull_init(self, *args):
        self.calls.append(("pull_init", args))
        state = FakePullState()
        if len(args[1]) == 9:
            state.words[10] = args[1][8]
        return state

    def afd_async_dispatch_send(self, *args, **kwargs):
        values = self._record(
            "dispatch_send",
            "x expert_ids comm_args comm_id max_seq_len batch_size hidden_size "
            "top_k moe_rank_num attn_rank_num route_expert_num_per_moe "
            "attn_rank_id world_size layer_index tp_size dynamic_quant group_name",
            args,
            kwargs,
        )
        return values[0]

    def afd_async_dispatch_recv(self, *args, **kwargs):
        values = self._record(
            "dispatch_recv",
            "x comm_args comm_id max_seq_len hidden_size top_k moe_rank_num "
            "attn_rank_num route_expert_num_per_moe moe_rank_id world_size "
            "tp_size dynamic_quant group_name",
            args,
            kwargs,
        )
        batch_size, hidden_size, expert_per_rank, tp_size = (
            values[3],
            values[4],
            values[8],
            values[11],
        )
        return (
            _FakeTensor((batch_size, hidden_size)),
            _FakeTensor((batch_size,), dtype="fp32"),
            _FakeTensor((5 + tp_size * (1 + expert_per_rank),), dtype="int64"),
            _FakeTensor((expert_per_rank,), dtype="int64"),
        )

    def afd_async_combine_send(self, *args, **kwargs):
        values = self._record(
            "combine_send",
            "expand_x comm_args batch_info comm_id max_seq_len hidden_size "
            "top_k moe_rank_num attn_rank_num route_expert_num_per_moe "
            "moe_rank_id world_size tp_size group_name",
            args,
            kwargs,
        )
        return values[0]

    def afd_async_combine_recv(self, *args, **kwargs):
        values = self._record(
            "combine_recv",
            "expand_x expert_ids expert_scales comm_args comm_id batch_size "
            "hidden_size top_k moe_rank_num attn_rank_num route_expert_num_per_moe "
            "attn_rank_id world_size group_name",
            args,
            kwargs,
        )
        return _FakeTensor((values[5], values[6]))

    def afd_mega_dispatch_send(self, *args, **kwargs):
        result = self.afd_async_dispatch_send(*args, **kwargs)
        self.calls[-1] = ("mega_dispatch_send", self.calls[-1][1])
        return result

    def afd_mega_combine_recv(self, *args, max_seq_len, tp_size, **kwargs):
        result = self.afd_async_combine_recv(*args, **kwargs)
        self.calls[-1] = (
            "mega_combine_recv",
            self.calls[-1][1] + (max_seq_len, tp_size),
        )
        return result


class _FakeTorch:
    def __init__(self):
        self.bfloat16 = "bf16"
        self.float16 = "fp16"
        self.float32 = "fp32"
        self.int32 = "int32"
        self.int64 = "int64"
        self.ops = SimpleNamespace(afd_ascend=_FakeCamOps())
        self.npu = SimpleNamespace(synchronize=lambda: None)

    def device(self, name):
        return name

    def empty(self, shape, *, dtype, device):
        return _FakeTensor(shape, dtype=dtype, device=device)

    def zeros(self, shape, *, dtype, device):
        return _FakeTensor(shape, dtype=dtype, device=device)


def cam_vllm_config(*, tp_size=1, pcp_size=1, extra_config=None, dtype="bf16"):
    return SimpleNamespace(
        speculative_config=None,
        additional_config={
            "afd": {
                "connector_extra_config": extra_config
                if extra_config is not None
                else {"attn_ranks_per_dp": 4},
            },
        },
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            data_parallel_rank=0,
            prefill_context_parallel_size=pcp_size,
            tensor_parallel_size=tp_size,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
        model_config=SimpleNamespace(
            dtype=dtype,
            hf_config=SimpleNamespace(
                hidden_size=16,
                num_experts_per_tok=2,
                n_routed_experts=8,
            ),
        ),
    )


def _afd_config(*, role: str):
    return AFDConfig(
        connector="CAMAsyncAFDConnector",
        role=role,
        num_attention_ranks=4,
        num_ffn_ranks=2,
    )


def _dp2_afd_config(*, role: str):
    return AFDConfig(
        connector="CAMAsyncAFDConnector",
        role=role,
        num_attention_ranks=8,
        num_ffn_ranks=8,
    )


def _topk_payload(batch_size: int, topk: int = 2):
    return {
        "topk_ids": _FakeTensor((batch_size, topk), dtype="int32"),
        "topk_weights": _FakeTensor((batch_size, topk), dtype="fp32"),
    }


def recording_cam_connector(
    monkeypatch, module, *, role="attention", mega=False, tp_size=4, pcp_size=1
):
    fake_torch = _FakeTorch()
    monkeypatch.setattr(module, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    connector = module.CAMAsyncAFDConnector(
        0,
        0,
        cam_vllm_config(
            pcp_size=pcp_size,
            extra_config={
                "attn_ranks_per_dp": tp_size,
                "ffn_mega_moe": mega,
                "dynamicQuant": 1,
            },
        ),
        _afd_config(role=role),
        0,
    )
    monkeypatch.setattr(
        connector.graph_startup, "phase", lambda phase, deadline=None: None
    )
    connector.ffn_session().initialize("npu:0", "recorded")
    connector._initialized = True
    fake_torch.ops.afd_ascend.calls.clear()
    return SimpleNamespace(connector=connector, torch=fake_torch)


class RecordingCAMTorch(_FakeTorch):
    """Record pinned writes, stream waits and probe launches at the torch API."""

    def __init__(self):
        super().__init__()
        self.copies = []
        self.routes = []
        self.stream = local()
        self.destroyed: list[SimpleNamespace] = []
        self.distributed = SimpleNamespace(destroy_process_group=self.destroyed.append)
        self.inference_mode = nullcontext
        self.npu.Stream = lambda device: object()
        self.npu.stream = self.use_stream
        self.npu.current_stream = lambda device=None: self.npu
        self.npu.Event = lambda: SimpleNamespace(
            record=lambda: None, query=lambda: True
        )

    def use_stream(self, stream):
        self.stream.current = stream
        return nullcontext()

    def ones(self, shape, *, dtype, device="cpu", pin_memory=False):
        tensor = _FakeTensor(shape, dtype=dtype, device=device)
        tensor.pinned = pin_memory
        return tensor

    def zeros(self, shape, *, dtype, device, pin_memory=False):
        dest = self.empty(shape, dtype=dtype, device=device)
        dest.pinned = pin_memory
        return dest

    def empty(self, shape, *, dtype, device):
        dest = super().empty(shape, dtype=dtype, device=device)

        def view(word_dtype):
            def copy(source, *, non_blocking):
                self.copies.append(
                    (dest, word_dtype, source, non_blocking, self.stream.current)
                )

            return SimpleNamespace(copy_=copy)

        dest.view = view
        return dest

    def tensor(self, routes, *, dtype, device):
        self.routes.append(routes)
        return SimpleNamespace(view=lambda *shape: _FakeTensor(shape, dtype=dtype))

    def full(self, shape, value, *, device):
        return _FakeTensor(shape, dtype="fp32", device=device)

    def isfinite(self, tensor):
        return SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: True))


class RecoveryTestWorld:
    """Real startup negotiation over a fresh in-memory Store per group."""

    def __init__(
        self,
        monkeypatch,
        module,
        *,
        mega=False,
        graph_role=None,
        tp=1,
        features=(),
        precision="W4A8",
        max_tokens=16,
        mp_ranks=(),
    ):
        self.tp = tp
        self.mp_ranks = mp_ranks
        self.features = features
        self.precision = precision
        self.max_tokens = max_tokens
        self.attention = max(2, tp * (2 if "sp" in features else 1))
        self.graph_role = graph_role
        self.retired_graphs = []
        self.mega = mega
        self.module = module
        self.torch = RecordingCAMTorch()
        if "draft" in features or "draft_graph" in features:
            monkeypatch.setitem(
                sys.modules,
                "vllm_ascend.models.deepseek_v4.dspark",
                SimpleNamespace(_get_dspark_num_mtp_layers=lambda hf: hf.n_mtp_layers),
            )
        self.stores = {}
        self.requests = []
        self.windows = {}
        monkeypatch.setitem(sys.modules, "torch", self.torch)
        monkeypatch.setitem(
            sys.modules,
            "vllm",
            SimpleNamespace(
                envs=SimpleNamespace(VLLM_PLUGINS=["afd_recovery"]),
            ),
        )
        monkeypatch.setattr(module, "torch", self.torch)
        monkeypatch.setattr(module, "init_afd_process_group", self.join)
        monkeypatch.setattr(module, "query_hccl_window", self.window)
        self.members = [self.connector(rank) for rank in range(self.attention + 2)]
        self.run(self.start)
        self.torch.ops.afd_ascend.calls.clear()

    def start(self, member):
        member.init_afd_connector()
        self.serve(member)

    def serve(self, member):
        if self.graph_role in ("ffn", "both") and member.world_rank >= self.attention:
            member.graph_startup.phase("warmup")
            member.graph_startup.phase("captured")
            member.graph_startup.service_ready()

    def connector(self, rank, change_id=None):
        attention = rank < self.attention
        local_tp = self.tp if attention else 1
        features = self.features if attention else ()
        dp_size = 2 if "sp" in features else 1
        config = cam_vllm_config(
            tp_size=local_tp,
            extra_config={
                "ffn_mega_moe": self.mega,
                "dynamicQuant": 1,
                "attn_ranks_per_dp": self.tp,
            },
        )
        config.parallel_config.__dict__.update(
            _api_process_count=1,
            distributed_executor_backend=(
                "mp" if local_tp > 1 or rank in self.mp_ranks else "uni"
            ),
            data_parallel_size=dp_size,
            data_parallel_size_local=dp_size,
            data_parallel_rank=rank // local_tp if dp_size > 1 else 0,
            enable_dbo="dbo" in features,
            use_ubatching="dbo" in features,
            num_ubatches=2,
            use_sequence_parallel_moe="sp" in features,
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
        )
        config.scheduler_config.async_scheduling = "async" in features
        config.scheduler_config.max_num_batched_tokens = self.max_tokens
        config.speculative_config = None
        role = "attention" if attention else "ffn"
        config.model_config.enforce_eager = self.graph_role not in (role, "both")
        config.kv_transfer_config = None
        config.lora_config = None
        config.cache_config = SimpleNamespace(enable_prefix_caching=False)
        config.model_config.hf_text_config = SimpleNamespace(
            model_type="deepseek_v4", num_hidden_layers=4
        )
        if self.graph_role or self.tp > 1 or self.features:
            config.compilation_config = SimpleNamespace(
                mode=0,
                cudagraph_mode=SimpleNamespace(
                    name="FULL_DECODE_ONLY" if attention else "FULL"
                ),
            )
            config.parallel_config.__dict__.update(
                nnodes_within_dp=1,
                pipeline_parallel_size=1,
                decode_context_parallel_size=1,
                enable_eplb=False,
            )
        layers: tuple[int, ...] = (3,)
        if "draft" in self.features or "draft_graph" in self.features:
            layers = (3, 4, 5, 6)
            draft = SimpleNamespace(
                num_hidden_layers=4,
                n_mtp_layers=3,
                dspark_block_size=5,
                dspark_target_layer_ids=[1, 2],
            )
            config.speculative_config = SimpleNamespace(
                method="dspark",
                enforce_eager=not attention or "draft_graph" not in features,
                num_speculative_tokens=5,
                draft_model_config=SimpleNamespace(hf_text_config=draft),
            )
        afd = AFDConfig(
            connector="CAMAsyncAFDConnector",
            async_dp=True,
            num_attention_ranks=self.attention,
            num_ffn_ranks=2,
            role=role,
            connector_extra_config=config.additional_config["afd"][
                "connector_extra_config"
            ],
            dp_rank_offset=rank // (local_tp * dp_size) if attention else None,
            ep_rank_offset=None if attention else rank - self.attention,
            change_id=change_id,
            host="fresh" if change_id else "old",
            port=1234,
        )
        role_rank = rank if attention else rank - self.attention
        member = self.module.CAMAsyncAFDConnector(0, 0, config, afd, role_rank)
        if not attention:
            member.graph_startup.plan = FFNGraphPlan(
                requested="eager" if config.model_config.enforce_eager else "full",
                signature="loaded",
                layer_ids=layers,
                quantization=self.precision,
            )
        return member

    def join(self, *, group_name, init_method, rank, store_callback, **kwargs):
        self.requests.append((group_name, init_method, rank))
        store = self.stores.setdefault(group_name, MemoryStore())
        store_callback(store)
        name = f"comm-{group_name}-{rank}"
        self.windows[name] = HCCLWindow(len(self.stores) * 1024, 512)
        backend = SimpleNamespace(
            get_hccl_comm_name=lambda r: name if r == rank else ""
        )
        return SimpleNamespace(_get_backend=lambda device: backend)

    def window(self, name, rank):
        assert name.endswith(f"-{rank}")
        return self.windows[name]

    def run(self, operation):
        with ThreadPoolExecutor(max_workers=len(self.members)) as pool:
            futures = [pool.submit(operation, member) for member in self.members]
            return [future.result(timeout=5) for future in futures]

    def replace_eager(self, change_id, rank, *, pause):
        """Replace one slot while all survivors use candidate preparation."""
        deadline = monotonic() + 5
        self.members[rank] = self.connector(rank, change_id)

        def switch(member):
            if member.world_rank == rank:
                self.start(member)
            else:
                old = member.ffn_session()
                if pause:
                    old.stop_submitting()
                    old.issue_cancel_copy()
                member.prepare_online_session(
                    change_id, "fresh", 1234, deadline, pause=pause
                )
                if not pause:
                    old.stop_submitting()
                    old.issue_cancel_copy()
                member.activate_online_session(change_id)
            return member.verify_session(change_id, deadline)

        return self.run(switch)

    def rebuild(self, change_id, *replacements):
        deadline = monotonic() + 5
        for rank in replacements:
            self.members[rank] = self.connector(rank, change_id)

        def switch(member):
            if member.world_rank in replacements:
                self.start(member)
                return member.is_initialized
            session = member.ffn_session()
            session.stop_submitting()
            session.issue_cancel_copy()
            result = member.rebuild_session(
                change_id,
                "fresh",
                1234,
                deadline,
                release_graph=lambda: self.retired_graphs.append(member.world_rank),
            )
            self.serve(member)
            return result

        return self.run(switch)
