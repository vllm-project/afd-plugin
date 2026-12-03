# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the afd-plugin project
"""Explicit test plugin: standalone FaaS F, Unix-socket transport, MR837 Device compute.

The FaaS backend module constructs its connector and runner by direct class
reference (``platforms/npu/backend.py``), so this plugin patches those module
symbols instead of the AFDConnectorFactory registry the vLLM serve mock uses.
Everything behind the patch stays production: checkpoint loading, the
MegaFFN service graph build, the persistent lifecycle and the host loop.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import pickle
import socket
import struct
import time


def send_packet(peer, value):
    payload = pickle.dumps(value, protocol=5)
    peer.sendall(struct.pack('!Q', len(payload)) + payload)


def recv_packet(peer):
    def read(size):
        data = bytearray()
        while len(data) < size:
            chunk = peer.recv(size - len(data))
            if not chunk:
                raise EOFError('mock peer closed before returning its transaction')
            data.extend(chunk)
        return data
    size, = struct.unpack('!Q', read(8))
    if size > 64 * 1024 * 1024:
        raise ValueError('mock packet exceeds test capacity')
    return pickle.loads(read(size))


def register():
    import torch
    from afd_plugin.connectors.npu.async_cam import (
        CAMAsyncAFDConnector,
        MegaFFNServiceBinding,
    )
    from afd_plugin.ffn_faas.platforms.npu import backend as faas_backend
    from afd_plugin.v1.worker.npu.async_ffn_model_runner import AsyncNPUFFNModelRunner
    from blockrt.models.mega_ffn.cam_service import CamServiceConfig
    from ffn_test_support import windows, dma_staging
    from ffn_test_support.fixture import Geometry, source_fixture, TOPK
    from ffn_test_support.service_local import Epoch

    if getattr(faas_backend, '_faas_service_mock_installed', False):
        return
    torch.set_num_threads(int(os.environ.get('AFD_SERVICE_TEST_THREADS', '8')))
    directory = Path(os.environ['AFD_SERVICE_MOCK_DIR'])
    address = str(directory / 'transport.sock')

    def record(event, **fields):
        row = dict(event=event, pid=os.getpid(), **fields)
        print('FAAS_SERVICE_MOCK ' + json.dumps(row), flush=True)
        with (directory / 'events.jsonl').open('a') as out:
            out.write(json.dumps(row) + '\n')

    class MockConnector(CAMAsyncAFDConnector):
        def prepare_megaffn_service(self, *, layer_ids, local_experts, device):
            if self.topk != TOPK or self.num_routed_experts != local_experts:
                raise ValueError('test fixture expert count / TopK mismatch')
            self.geometry = Geometry(lanes=1, hidden=self.hidden_size, capacity=32,
                                     block_dim=28, layer_ids=layer_ids, local_experts=local_experts)
            self.owner = windows.windows(torch, self.geometry, device)
            config = CamServiceConfig(lanes=1, layer_ids=layer_ids, local_experts=local_experts,
                                      max_tokens=self.geometry.max_tokens, max_padded=self.geometry.max_rows,
                                      p_budget=16, d_budget=16, task_slots=192, block_dim=28,
                                      batch_strategy='budget', aicpu_core_counts=(2, 13, 13))
            return MegaFFNServiceBinding(owner=self.owner, config=config, group_name='',
                                         num_topk=self.owner.cfg['num_topk'],
                                         recv_rank=self.owner.cfg['recv_rank'], device=device)

        def init_afd_connector(self):
            if self.is_initialized:
                return
            self.graph_startup.mode = 'eager'
            self.peer = None
            self.listener = None
            if self.afd_config.role == 'ffn':
                # Same local transport contract as the serve-side mock: the
                # instrumented Attention peer connects here and exchanges one
                # routed request per transaction.
                self.listener = socket.socket(socket.AF_UNIX)
                self.listener.bind(address)
                self.listener.listen(1)
                self.listener.settimeout(.2)
            self._initialized = True
            record('connector_ready', role=self.afd_config.role, entry='faas')

        def recv_attn_output(self, *args, **kwargs):
            raise AssertionError('DR must execute inside MegaFFN Service Graph')

        def send_ffn_output(self, *args, **kwargs):
            raise AssertionError('CS must execute inside MegaFFN Service Graph')

        def close(self):
            if self.peer is not None:
                self.peer.close()
            if self.listener is not None:
                self.listener.close()
                Path(address).unlink(missing_ok=True)
            self._session.release()
            self._initialized = False

    class MockRunner(AsyncNPUFFNModelRunner):
        def initialize_afd_connector(self):
            set_timeout = ctypes.CDLL("libascendcl.so").aclrtSetOpExecuteTimeOut
            set_timeout.argtypes = [ctypes.c_uint32]
            set_timeout.restype = ctypes.c_int
            rc = set_timeout(1800)
            if rc:
                raise RuntimeError(f"test-only execute timeout setup failed: {rc}")
            record('test_execute_timeout', seconds=1800)
            # The FaaS attach path never calls load_model; the backend build
            # (and its binding) runs inside initialize_afd_connector instead.
            super().initialize_afd_connector()
            # Production defers a build failure into the negotiated plan so
            # Attention fails fast; this test must stop loudly with the real
            # cause instead of stumbling over missing binding diagnostics.
            plan = self.connector.graph_startup.plan
            if plan is not None and plan.executor_error:
                raise RuntimeError(
                    f"FFN compute backend failed to build: {plan.executor_error}"
                )
            backend = self.compute_backend
            layers = backend.layer_ids
            self.geometry = self.connector.geometry
            self.owner = self.connector.owner
            for bundle in self.model.get_expert_weight_bundles().values():
                record('expert_contract', dynamic_eplb=bundle.dynamic_eplb,
                       shared=bundle.shared_experts, activation=bundle.activation,
                       quant=bundle.quant_format, routed_scaling=bundle.routed_scaling_factor)
            for layer_id, bundle in self.model.get_expert_weight_bundles().items():
                record('fp4_loaded', layer=layer_id, w13_shape=list(bundle.w13.shape),
                       dtype=str(bundle.w13.dtype),
                       scale_shape=None if bundle.w13_scale is None else list(bundle.w13_scale.shape))
            bank = backend.service_weights
            record('fp8_bank', w13_shape=list(bank.w13.shape), w13_dtype=str(bank.w13.dtype),
                   w2_shape=list(bank.w2.shape), scale_dtype=str(bank.w13_scale.dtype),
                   swiglu_limit=self.model_config.hf_config.swiglu_limit)
            self.epoch = 0
            record('faas_weights_loaded', model=type(self.model).__name__, layers=layers,
                   weight_groups=len(bank.group_keys), model_bytes=self.model_memory_usage)

        @torch.inference_mode()
        def execute_connector_driven_step(self, shutdown_requested=False):
            if shutdown_requested:
                return super().execute_connector_driven_step(True)
            try:
                peer, _ = self.connector.listener.accept()
            except socket.timeout:
                return True
            peer.settimeout(180)
            try:
                request = recv_packet(peer)
                x, ids, weights = request['x'], request['ids'], request['weights']
                if x.dtype != torch.bfloat16 or tuple(x.shape) != (len(ids), self.geometry.hidden):
                    raise ValueError('invalid mock activation shape/dtype')
                rows = tuple(row.view(torch.uint8).numpy().tobytes() for row in x)
                fixture = source_fixture(self.geometry, phase=0,
                    layer_slot=self.geometry.layer_ids.index(request['layer']),
                    txn_id=self.epoch + 1, epoch=self.epoch, tokens=len(x), rows=rows,
                    expert_ids=ids.tolist(), expert_weights=weights.tolist())
                epoch = Epoch(self.epoch + 1, (fixture,), fixture.payload, fixture.control)
                dma_staging.publish_epoch(torch, self.owner, epoch)
                if not super().execute_connector_driven_step():
                    raise RuntimeError('F stopped while a request was pending')
                self.epoch += 1
                # Synchronous DMA only: no ordinary NPU kernel on the persistent stream.
                destination = ctypes.create_string_buffer(self.geometry.return_bytes)
                code = dma_staging._memcpy()(ctypes.addressof(destination), len(destination),
                    self.owner.return_payloads[0].data_ptr(), len(destination), 2)
                if code:
                    raise RuntimeError(f'mock result D2H failed: {code}')
                routes = torch.frombuffer(destination, dtype=torch.bfloat16).clone().reshape(
                    self.geometry.capacity, TOPK, self.geometry.return_stride // 2)[:len(x), :, :self.geometry.hidden]
                if not bool(torch.isfinite(routes).all()):
                    raise AssertionError('nonfinite MegaFFN return')
                # Optional precision evidence: tensors are already on Host in this mock.
                capture_dir = os.environ.get('AFD_SERVICE_CAPTURE_DIR')
                if capture_dir:
                    capture = Path(capture_dir)
                    capture.mkdir(parents=True, exist_ok=True)
                    torch.save(dict(request=request, routes=routes,
                                    epoch=self.epoch,
                                    swiglu_limit=self.model_config.hf_config.swiglu_limit),
                               capture / f'epoch-{self.epoch:06d}.pt')
                send_packet(peer, dict(routes=routes.contiguous(), layer=request['layer'], epoch=self.epoch))
                record('ffn_transaction', epoch=self.epoch, layer=request['layer'], tokens=len(x),
                       lifecycle=self.compute_backend.service_lifecycle())
                return True
            except Exception as error:
                send_packet(peer, dict(error=f'{type(error).__name__}: {error}'))
                raise
            finally:
                peer.close()

        def shutdown(self):
            backend = self.compute_backend
            service = backend.service if backend is not None else None
            super().shutdown()
            if service is not None:
                record('ffn_shutdown', lifecycle=service.service_lifecycle())

    # Test plugin replaces only the direct construction seam of the FaaS
    # backend module. Checkpoint loading, the MegaFFN service graph build,
    # the persistent lifecycle and the host loop remain production.
    faas_backend.CAMAsyncAFDConnector = MockConnector
    faas_backend.AsyncNPUFFNModelRunner = MockRunner
    faas_backend._faas_service_mock_installed = True
    record('test_plugin_enabled', transport='host_unix_socket', production_cross_card=False)
