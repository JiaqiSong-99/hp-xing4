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
"""Xing4 multi-latent attention projection, rotary encoding and statistics."""

from __future__ import annotations

from functools import partial
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.functional.npu_fusion_attention import (
    _prepare_fusion_attention_context,
    PACKED_SEQUENCE_ARGUMENTS,
)
from hyper_parallel.components.modules.attention.multi_latent_attention import (
    MultiLatentAttention,
    MultiLatentAttentionModule,
)
from hyper_parallel.components.modules.attention.multi_latent_attention.multi_latent_attention import apply_mla_rope
from hyper_parallel.components.modules.rms_norm_family import RMSNorm
from hyper_parallel.models.replacement import module_replacement


def fusion_attention_with_logit_maxima(module: nn.Module, query: torch.Tensor, key: torch.Tensor,
                                       value: torch.Tensor, attention_mask: torch.Tensor | None,
                                       **kwargs: Any) -> tuple[torch.Tensor, None]:
    """Run causal TND attention and accumulate maxima for QK clipping.

    Query/key are BNSD, value is BNSV, and output is BSNV. CP supplies
    packed sequence boundaries and the head range within the TP shard."""
    # Keep model construction available without the optional execution backend.
    import torch_npu  # pylint: disable=import-outside-toplevel

    del attention_mask
    if kwargs.get("indices") is not None or kwargs.get("dropout", 0.0):
        raise ValueError("Xing4 multi-latent attention requires dense attention with dropout=0")
    batch, heads, sequence = query.shape[:3]
    options = dict(kwargs)
    head_offset = options.pop("mla_head_offset", 0)
    local_heads = options.pop("mla_local_heads", heads)
    if not any(options.get(name) is not None for name in PACKED_SEQUENCE_ARGUMENTS):
        options["actual_seq_len"] = tuple(range(sequence, batch * sequence + 1, sequence))
    context = _prepare_fusion_attention_context(module, query, key, value, None, options)
    output, softmax_max = torch_npu.npu_fusion_attention(
        context.query, context.key, context.value, heads, context.input_layout,
        pse=None, padding_mask=None, atten_mask=context.attention_mask, scale=kwargs["scaling"],
        pre_tockens=context.pre_tokens, next_tockens=context.next_tokens, keep_prob=1.0,
        inner_precise=0, sparse_mode=context.sparse_mode, actual_seq_qlen=context.query_lengths,
        actual_seq_kvlen=context.key_lengths, softmax_layout="TND")[:2]
    if module.training and module.record_logit_maxima:
        # QK clipping consumes detached maxima over the token and redundant-lane axes.
        maximum = softmax_max.detach().amax(dim=(0, 2))
        if heads != local_heads:
            # Ulysses owns a subset of TP-local heads; QK clipping's MAX reduction joins them.
            placed = maximum.new_full((local_heads,), float("-inf"))
            placed[head_offset:head_offset + heads] = maximum
            maximum = placed
        module.max_logits = maximum if module.max_logits is None else torch.maximum(module.max_logits, maximum)
    return output.view(batch, sequence, heads, -1), None


def _xing4_rotary(tensor: torch.Tensor, positions: tuple[torch.Tensor, torch.Tensor] | None,
                  *, interleaved: bool, fused: bool, use_nope: bool = False) -> torch.Tensor:
    """Preserve unrotated latent-attention channels or apply FP32 rotary."""
    if use_nope:
        return tensor
    return apply_mla_rope(
        tensor.float(), positions, interleaved=interleaved, use_fused_rotary_pos_emb=fused,
    ).to(tensor.dtype)


class Xing4MultiLatentAttention(MultiLatentAttentionModule):
    """Fuse multi-latent projections with FP32 rotary and per-head maxima.

    The decoder applies the recipe's latent-norm epsilon and attention scaling
    to the official module before this wrapper snapshots them.
    """

    def __init__(self, module: nn.Module) -> None:
        """Adopt the official attention weights and select the rotary implementation."""
        super().__init__(module=module, attention_interface=fusion_attention_with_logit_maxima)
        if not self.rotary_interleaved:
            raise ValueError("Xing4 multi-latent attention requires interleaved rotary weights")
        self.q_a_layernorm = RMSNorm(module=self.q_a_layernorm)
        self.kv_a_layernorm = RMSNorm(module=self.kv_a_layernorm)
        self.apply_position = partial(_xing4_rotary, interleaved=self.rotary_interleaved,
                                      fused=getattr(self.config, "apply_rope_fusion", False),
                                      use_nope=getattr(self.config, "mla_use_nope", False))
        self.record_logit_maxima = False
        self.max_logits: torch.Tensor | None = None


@module_replacement
def build_multi_latent_attention(
    *, config: Any = None, layer_idx: int = 0, source: nn.Module | None = None,
    options: dict[str, Any] | None = None, module: nn.Module | None = None,
    module_fqn: str = "", context: Any = None,
    strategy: str = "expanded_ulysses", overlap: bool = False,
    ulysses_degree: int | None = None, kv_exchange: str = "all_gather",
) -> nn.Module:
    """Construct Xing4 MLA and select its local or CP member through the public family.

    This is both the architecture constructor and the module-replacement
    factory. Both prepared members retain the source rotary semantics and
    logit statistics while the public family owns projections and parallelism.
    """
    if module is not None:
        attention = MultiLatentAttention(
            module=module, module_fqn=module_fqn, context=context,
            strategy=strategy, overlap=overlap, ulysses_degree=ulysses_degree,
            kv_exchange=kv_exchange,
        )
        attention.apply_position = module.apply_position
        attention.attention_type, attention.backend = module.attention_type, module.backend
        attention.record_logit_maxima, attention.max_logits = module.record_logit_maxima, module.max_logits
        return attention

    if config is None or source is None:
        raise ValueError("Xing4 multi-latent attention requires config and a source attention")
    settings = dict(options or {})
    backend = settings.pop("backend", "cann")
    if settings or backend != "cann":
        raise ValueError("Xing4 multi-latent attention accepts only backend=cann")
    source.q_a_layernorm.variance_epsilon = config.rms_norm_eps
    source.kv_a_layernorm.variance_epsilon = config.rms_norm_eps
    if config.attention_softmax_scale is not None:
        source.scaling = config.attention_softmax_scale
    result = Xing4MultiLatentAttention(source)
    result.backend = backend
    result.attention_type = "mla"
    result.layer_idx = layer_idx
    return result
