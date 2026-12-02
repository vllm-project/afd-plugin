# DeepSeek-V4-Flash with AFD_ASYNC on Ascend 950

Use four Attention ranks (DP2/TP2) and four FFN ranks (EP4/TP1) with the eager MRV2 runners. `CAMAsyncAFDConnector` selects the plugin's registered-buffer transport. The Attention-side MoE runner sends its valid local rows and restores the TP token layout on return. The FFN applies the loaded MXFP4 weights to each selected layer/expert group.

Use the project's vLLM 0.34 pins and the SparseFlashMla dependency patch in this directory. The patch sizes SAS metadata for the actual producer; QLI has a separate 1024-word buffer. The independent `CAMAsyncMegaAFDConnector` has its own operators and recipe.

[Board setup and acceptance](ascend950_board.md) · [Transport design](../../../../docs/design/npu/ascend950_afd_async_registered.md)
