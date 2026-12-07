# AFD documentation

## Deploy and use

1. [Install](installation.md) the pinned CUDA or Ascend environment.
2. Check [supported configurations and validation limits](support.md).
3. Choose a [deployment recipe](../recipe/README.md) and configure the
   [Attention/FFN roles and environment variables](configuration.md).

| Backend | Connector guides | Standalone FFN service |
| --- | --- | --- |
| CUDA | [NCCL P2P](gpu/NCCL_P2P_CONNECTOR_USER_GUIDE.md), [DeepEP M2N](gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md) | [Standalone GPU FFN](gpu/STANDALONE_FFN_SERVICE.md) |
| Ascend NPU | [CAMP2P](npu/CAM_P2P_CONNECTOR_USER_GUIDE.md), [CAM async](npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md), [CAM async Mega (A5)](npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md) | [Standalone CAM FFN](npu/STANDALONE_FFN_SERVICE.md) |

## Source of truth

Each operational topic has one canonical owner; other guides should link to it
rather than restating overlapping matrices or defaults:

| Topic | Canonical document |
| --- | --- |
| Runtime stack pins and installation | [Installation](installation.md) |
| Supported models, connectors, and hardware evidence | [Supported configurations](support.md) |
| `--additional-config` schema and environment variables | [Configuration](configuration.md) |
| Runnable launch scripts and multi-pod layouts | [Recipes](../recipe/README.md) |
| Module boundaries, code ownership, and invariants | [Module design index](design/module/index.md) |

## Develop

- [Module design and code ownership](design/module/index.md)
- [Contribution rules](../AGENTS.md) and [test maintenance](UT_MAINTENANCE.md)
- [Native operator builds](../csrc/README.md)
- NPU design: [Async FFN runtime](design/npu/async_ffn_runtime.md) and
  [routed CAM operators](design/npu/cam_async_routed_ops.md)

## Validate and troubleshoot

- [Model serving and accuracy E2E](../tests/e2e/README.md), including
  [multi-pod deployments](../tests/e2e/multi_pod/README.md)
- [GPU connector tests](../tests/gpu/README.md)
- [NPU runtime and operator tests](../tests/npu/README.md)
- [Decode-only benchmark](../tools/benchmarks/README.md)
- [NPU troubleshooting](npu/TROUBLESHOOTING.md)
- Historical measurement: [Layered W13/W2 graph validation](reports/layered_w2_mdl_validation.md)
  (environment, source revisions, and results retained with the report)
