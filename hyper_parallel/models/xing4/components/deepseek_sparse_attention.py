# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Xing4 DeepSeek sparse attention construction and configuration."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from torch import nn

from hyper_parallel.components.modules.attention.deepseek_sparse_attention import (
    DeepseekSparseAttention, DeepseekSparseAttentionModule,
)
from hyper_parallel.models.replacement import module_replacement


def _deepseek_sparse_attention_config(config: Any, layer_idx: int, options: Mapping[str, Any]) -> Any:
    """Resolve the Xing4 sparse-attention profile on a private config copy."""
    settings = dict(options)
    backend = settings.pop("backend", "cann")
    if backend != "cann":
        raise ValueError("Xing4 DeepSeek sparse attention requires backend=cann")
    allowed = {
        "index_n_heads", "index_head_dim", "index_topk", "dsa_loss_coeff", "freeze_dsa",
        "index_rope_interleaved", "kv_cp_strategy", "cp_comm_overlap", "dense_warmup",
    }
    if set(settings) - allowed:
        raise ValueError(f"Unsupported DeepSeek sparse-attention options: {sorted(set(settings) - allowed)}")
    sparse_config = deepcopy(config)
    defaults = {
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 2048,
        "dsa_loss_coeff": 0.0,
        "freeze_dsa": False,
        "index_rope_interleaved": False,
    }
    for key, default in defaults.items():
        configured = getattr(config, key, default)
        if key == "freeze_dsa":
            configured = getattr(config, key, getattr(config, "freeze_DSA", default))
        setattr(sparse_config, key, settings.get(key, configured))
    if min(sparse_config.index_n_heads, sparse_config.index_topk) <= 0:
        raise ValueError("DeepSeek sparse-attention index_n_heads and index_topk must be positive")
    if sparse_config.index_head_dim <= 0 or sparse_config.index_head_dim < sparse_config.qk_rope_head_dim:
        raise ValueError("DeepSeek sparse-attention index_head_dim must cover qk_rope_head_dim")
    if not isinstance(sparse_config.freeze_dsa, bool):
        raise ValueError("DeepSeek sparse-attention freeze_dsa must be a bool")
    sparse_config.freeze_DSA = sparse_config.freeze_dsa
    sparse_config.layer_idx = layer_idx
    if config.attention_softmax_scale is not None:
        sparse_config.scaling = config.attention_softmax_scale
    return sparse_config


@module_replacement
def build_deepseek_sparse_attention(
    *, config: Any = None, layer_idx: int = 0, source: nn.Module | None = None,
    options: Mapping[str, Any] | None = None, context: Mapping[str, Any] | None = None,
    module: nn.Module | None = None, module_fqn: str = "",
) -> nn.Module:
    """Build Xing4 sparse attention, then select its public local or CP family.

    Source conversion preserves the model-owned initializer and norm epsilon.
    The complete local module is executable before preparation; the family
    receives its final KV domain when the job topology becomes available.
    """
    if module is not None:
        topology = context or {}
        attention = DeepseekSparseAttention(
            module=module, module_fqn=module_fqn, context=topology,
            kv_cp_size=topology.get("cp_size", 1),
            kv_cp_strategy=module.kv_cp_strategy,
            cp_comm_overlap=module.cp_comm_overlap,
            dense_warmup=module._dense_warmup_override,
        )
        attention.backend, attention.attention_type = module.backend, module.attention_type
        attention.record_logit_maxima, attention.max_logits = module.record_logit_maxima, module.max_logits
        return attention

    if config is None or source is None:
        raise ValueError("Xing4 DeepSeek sparse attention requires config and a source attention")
    settings = dict(options or {})
    sparse_config = _deepseek_sparse_attention_config(config, layer_idx, settings)
    source.config = sparse_config
    source.q_a_layernorm.variance_epsilon = config.rms_norm_eps
    source.kv_a_layernorm.variance_epsilon = config.rms_norm_eps
    if config.attention_softmax_scale is not None:
        source.scaling = config.attention_softmax_scale
    factory_kwargs = {"device": source.q_a_proj.weight.device, "dtype": source.q_a_proj.weight.dtype}
    source.indexer = nn.Module()
    source.indexer.wq_b = nn.Linear(
        config.q_lora_rank, sparse_config.index_n_heads * sparse_config.index_head_dim,
        bias=False, **factory_kwargs,
    )
    source.indexer.wk = nn.Linear(config.hidden_size, sparse_config.index_head_dim, bias=False, **factory_kwargs)
    source.indexer.k_norm = nn.LayerNorm(sparse_config.index_head_dim, eps=config.rms_norm_eps, **factory_kwargs)
    source.indexer.weights_proj = nn.Linear(config.hidden_size, sparse_config.index_n_heads,
                                          bias=False, **factory_kwargs)
    source.indexer.rotary_interleaved = sparse_config.index_rope_interleaved
    attention = DeepseekSparseAttentionModule(
        module=source, kv_cp_strategy=settings.get("kv_cp_strategy", "allgather"),
        cp_comm_overlap=settings.get("cp_comm_overlap", False), dense_warmup=settings.get("dense_warmup"),
    )
    attention.backend = "cann"
    attention.attention_type = "dsa"
    if context is not None:
        return build_deepseek_sparse_attention(module=attention, module_fqn=module_fqn, context=context)
    return attention
