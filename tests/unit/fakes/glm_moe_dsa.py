# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""GLM-5.3 (``glm_moe_dsa``) config facts for CPU contract tests.

Layer schedule and expert counts come from the published ``zai-org/GLM-5.3``
checkpoint; widths are shrunk so the fixtures stay small.
"""

from types import SimpleNamespace

GLM53_NUM_HIDDEN_LAYERS = 78
GLM53_FIRST_K_DENSE_REPLACE = 3
GLM53_N_ROUTED_EXPERTS = 256
GLM53_INDEX_TOPK = 2048
# The MTP layer follows the decoder layers in the checkpoint.
GLM53_MTP_LAYER = GLM53_NUM_HIDDEN_LAYERS
GLM53_MOE_LAYERS = tuple(range(GLM53_FIRST_K_DENSE_REPLACE, GLM53_NUM_HIDDEN_LAYERS))


def glm53_hf_config() -> SimpleNamespace:
    """GLM-5.3's layer schedule and MoE layout with small widths."""
    return SimpleNamespace(
        model_type="glm_moe_dsa",
        first_k_dense_replace=GLM53_FIRST_K_DENSE_REPLACE,
        hidden_act="silu",
        hidden_size=8,
        index_topk=GLM53_INDEX_TOPK,
        intermediate_size=16,
        moe_intermediate_size=8,
        moe_layer_freq=1,
        n_group=1,
        n_routed_experts=GLM53_N_ROUTED_EXPERTS,
        n_shared_experts=1,
        norm_topk_prob=True,
        num_experts_per_tok=8,
        num_hidden_layers=GLM53_NUM_HIDDEN_LAYERS,
        num_nextn_predict_layers=1,
        rms_norm_eps=1e-5,
        routed_scaling_factor=2.5,
        scoring_func="sigmoid",
        tie_word_embeddings=False,
        topk_group=1,
        topk_method="noaux_tc",
        vocab_size=32,
    )
