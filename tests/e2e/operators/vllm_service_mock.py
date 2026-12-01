# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the afd-plugin project
"""Explicit test plugin: real vLLM A/F, Unix-socket transport, MR837 Device compute."""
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
    from afd_plugin.connectors.factory import AFDConnectorFactory
    from afd_plugin.connectors.npu.async_cam import CAMAsyncAFDConnector
    from afd_plugin.v1.worker.npu import ffn_worker
    from afd_plugin.v1.worker.npu.async_ffn_model_runner import AsyncNPUFFNModelRunner
    from blockrt.models.mega_ffn.cam_service import CamServiceConfig
    from ffn_test_support import windows, dma_staging
    from ffn_test_support.fixture import Geometry, source_fixture, TOPK
    from ffn_test_support.service_local import Epoch

    if ffn_worker.AsyncNPUFFNModelRunner.__module__ == __name__:
        return
    torch.set_num_threads(8)
    directory = Path(os.environ['AFD_SERVICE_MOCK_DIR'])
    address = str(directory / 'transport.sock')

    def record(event, **fields):
        row = dict(event=event, pid=os.getpid(), **fields)
        print('VLLM_SERVICE_MOCK ' + json.dumps(row), flush=True)
        with (directory / 'events.jsonl').open('a') as out:
            out.write(json.dumps(row) + '\n')

    class MockConnector(CAMAsyncAFDConnector):
        def init_afd_connector(self):
            if self.is_initialized:
                return
            self.graph_startup.mode = 'eager'
            self.peer = None
            self.listener = None
            if self.afd_config.role == 'ffn':
                self.listener = socket.socket(socket.AF_UNIX)
                self.listener.bind(address)
                self.listener.listen(1)
                self.listener.settimeout(.2)
            self._initialized = True
            record('connector_ready', role=self.afd_config.role)

        def send_attn_output(self, hidden_states, context, **kwargs):
            if self.peer is not None:
                raise RuntimeError('mock supports one in-flight transaction')
            self.input = dict(layer=context.metadata.layer_idx,
                              x=hidden_states.detach().cpu(),
                              ids=kwargs['topk_ids'].detach().cpu(),
                              weights=kwargs['topk_weights'].detach().cpu())
            deadline = time.monotonic() + 180
            while True:
                peer = socket.socket(socket.AF_UNIX)
                peer.settimeout(180)
                try:
                    peer.connect(address)
                    break
                except (FileNotFoundError, ConnectionRefusedError):
                    peer.close()
                    if time.monotonic() >= deadline:
                        raise TimeoutError('F mock connector was not ready')
                    time.sleep(.1)
            self.peer = peer
            send_packet(peer, self.input)

        def recv_ffn_output(self, ref_tensor, ubatch_idx=0, **kwargs):
            response = recv_packet(self.peer)
            self.peer.close()
            self.peer = None
            if 'error' in response:
                raise RuntimeError(response['error'])
            raw = response['routes']
            request = self.input
            if response['layer'] != request['layer'] or raw.shape != (*request['ids'].shape, self.hidden_size):
                raise AssertionError('mock response identity/shape mismatch')
            result = (raw.float() * request['weights'].float().unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
            record('attention_return', layer=request['layer'], tokens=len(result), oracle=False,
                   epoch=response['epoch'])
            return result.to(ref_tensor.device)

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
        def load_model(self):
            super().load_model()
            set_timeout = ctypes.CDLL("libascendcl.so").aclrtSetOpExecuteTimeOut
            set_timeout.argtypes = [ctypes.c_uint32]
            set_timeout.restype = ctypes.c_int
            rc = set_timeout(1800)
            if rc:
                raise RuntimeError(f"test-only execute timeout setup failed: {rc}")
            record('test_execute_timeout', seconds=1800)
            expert_layers = self._get_mxfp_expert_layers()
            layers = tuple(sorted(expert_layers))
            expert_counts = {layer.experts.routed_experts.w13_weight.shape[0]
                             for layer in expert_layers.values()}
            if len(expert_counts) != 1:
                raise ValueError('service fixture requires equal local expert counts across layers')
            local_experts = expert_counts.pop()
            self.geometry = Geometry(lanes=1, hidden=self.connector.hidden_size, capacity=32,
                                     block_dim=28, layer_ids=layers, local_experts=local_experts)
            if self.connector.topk != TOPK or self.connector.num_routed_experts != local_experts:
                raise ValueError('test fixture expert count / TopK mismatch')
            self.owner = windows.windows(torch, self.geometry, self.device)
            cfg = CamServiceConfig(lanes=1, layer_ids=layers, local_experts=local_experts,
                                   max_tokens=self.geometry.max_tokens, max_padded=self.geometry.max_rows,
                                   p_budget=16, d_budget=16, task_slots=192, block_dim=28,
                                   batch_strategy='budget', aicpu_core_counts=(2, 13, 13))
            for layer in self._get_mxfp_expert_layers().values():
                e = layer.experts
                record('expert_contract', dynamic_eplb=e.routed_experts.dynamic_eplb, shared=str(e._shared_experts), activation=str(e.routed_experts.activation), moe=str(e.moe_config))
            for layer_id, layer in self._get_mxfp_expert_layers().items():
                e = layer.experts.routed_experts
                record('fp4_loaded', layer=layer_id, w13_shape=list(e.w13_weight.shape), dtype=str(e.w13_weight.dtype), scale_shape=list(e.w13_weight_scale.shape))
            self.build_megaffn_service(self.owner, cfg, '')
            bank = self._service_runner.model.weights
            record('fp8_bank', w13_shape=list(bank.w13.shape), w13_dtype=str(bank.w13.dtype), w2_shape=list(bank.w2.shape), scale_dtype=str(bank.w13_scale.dtype), swiglu_limit=self.model_config.hf_config.swiglu_limit)
            self.epoch = 0
            record('vllm_weights_loaded', model=type(self.model).__name__, layers=layers,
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
                # No extra Device copy; disabled unless the test user requests capture.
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
                       lifecycle=self._service_runner.service_lifecycle())
                return True
            except Exception as error:
                send_packet(peer, dict(error=f'{type(error).__name__}: {error}'))
                raise
            finally:
                peer.close()

        def shutdown(self):
            service = self._service_runner
            super().shutdown()
            if service is not None:
                record('ffn_shutdown', lifecycle=service.service_lifecycle())

    # Test plugin replaces only the connector boundary and initialization seam.
    # vLLM CLI, model loader, AFD Workers and their receive loop remain real.
    registration = AFDConnectorFactory._registry['CAMAsyncAFDConnector']
    AFDConnectorFactory._registry['CAMAsyncAFDConnector'] = registration._replace(load_connector=lambda: MockConnector)
    ffn_worker.AsyncNPUFFNModelRunner = MockRunner
    record('test_plugin_enabled', transport='host_unix_socket', production_cross_card=False)
