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
"""Xing4 causal language model with model-owned routing, residual and MTP semantics."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from functools import partial
from math import isfinite, prod
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.utils import ModelOutput

from hyper_parallel.components.functional.aux_loss import aux_loss_auto_scale
from hyper_parallel.components.functional.mhc_post import mhc_post
from hyper_parallel.components.functional.mhc_pre import mhc_pre
from hyper_parallel.components.losses.chunked_cross_entropy import chunked_cross_entropy
from hyper_parallel.components.losses.moe_aux_loss import sequence_load_balancing_loss
from hyper_parallel.components.modules import KimiDeltaAttention, KimiDeltaAttentionModule, KimiRMSNormGated
from hyper_parallel.components.modules.engram import EngramModule
from hyper_parallel.components.modules.moe.grouped_experts import GroupedExpertsConfig
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsModule
from hyper_parallel.components.modules.moe.moe_utils import (
    accumulate_router_load, balanced_expert_indices, local_router_metadata, update_router_bias, validate_router_layout,
)
from hyper_parallel.components.modules.mtp import MTPLayer, build_mtp
from hyper_parallel.components.modules.rms_norm_family import RMSNormModule
from hyper_parallel.core.utils.communication import differentiable_all_reduce, gather_counts_via_all_gather
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.distributed.module_binding import MeshBinding, ParallelBinding, ParallelModuleSpec
from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.models.materialization import register_rebuildable_buffer
from hyper_parallel.models.xing4.components.multi_latent_attention import build_multi_latent_attention
from hyper_parallel.models.xing4.architecture import (
    architecture_fingerprint, build_attention, normalize_architecture, register_attention,
)
from hyper_parallel.models.xing4.components.deepseek_sparse_attention import build_deepseek_sparse_attention
from hyper_parallel.models.xing4.configuration import ENGRAM_HOST_BUDGET_DEFAULTS, load_engram_assets, load_xing4_config
from hyper_parallel.models.xing4.components.attention_residual import Xing4AttentionResidual
from hyper_parallel.models.xing4.transformer.configuration_xing4_0 import Xing4_0Config
from hyper_parallel.models.xing4.transformer.modeling_xing4_0 import (
    Xing4_0DecoderLayer,
    Xing4_0ForCausalLM,
    Xing4_0HyperConnection,
    Xing4_0Model,
    Xing4_0MoE,
    Xing4_0PreTrainedModel,
    Xing4_0RMSNorm,
    Xing4_0TopkRouter,
)

__all__ = [
    "Xing4ForCausalLM",
    "build_model",
    "create_config",
]

# MindFormers recipe options this model does not implement. Nothing here reads
# them, so accepting a different value would train something other than what the
# recipe asks for, without any error: ``mhc_pre`` has no CMHC, HC-head or clamp
# argument at all. ``create_config`` supplies the one supported value when the
# recipe leaves the option out, and names the option when it does not.
_REQUIRED_OPTIONS = {
    "use_fused_mhc": True,
    "enable_cmhc": False,
    "enable_hc_head": False,
    "hc_sinkhorn_clamp": None,
    "mhc_h_res_clamp_min": None,
    "mhc_h_res_clamp_max": None,
    "swiglu_limit": None,
    "swiglu_compute_dtype": None,
}


def build_kda(*, config: Any, layer_idx: int, source: nn.Module, options: dict[str, Any]) -> nn.Module:
    """Construct KDA through the public module family using a layer-local config."""
    del source
    settings = dict(options)
    family_keys = {
        "backend", "conv_backend", "chunk_size", "input_layout", "ulysses_degree",
        "state_cp_method", "allgather_group_size",
    }
    dimensions = {
        "num_heads": config.num_attention_heads,
        "num_v_heads": getattr(config, "num_v_heads", None),
        "head_k_dim": getattr(config, "head_k_dim", 128),
        "head_v_dim": getattr(config, "head_v_dim", 128),
        "conv_kernel_size": getattr(config, "conv_kernel_size", 4),
        "gate_lower_bound": getattr(config, "gate_lower_bound", -5.0),
        "use_full_rank_gate": getattr(config, "use_full_rank_gate", True),
        "rms_norm_eps": config.rms_norm_eps,
    }
    for name in tuple(dimensions):
        dimensions[name] = settings.pop(name, dimensions[name])
    family_options = {name: settings.pop(name) for name in tuple(settings) if name in family_keys}
    if settings:
        raise ValueError(f"Unsupported KDA options: {sorted(settings)}")
    kda_config = deepcopy(config)
    kda_config.layer_idx = layer_idx
    for name, value in dimensions.items():
        setattr(kda_config, name, value)
    return KimiDeltaAttention(config=kda_config, **family_options)


register_attention("mla", build_multi_latent_attention)
register_attention("kda", build_kda)
register_attention("dsa", build_deepseek_sparse_attention)


class Xing4FusedHyperConnection(Xing4_0HyperConnection):
    """Adapt official mHC parameters to the shared NPU pre operation."""

    def __init__(self, module: Xing4_0HyperConnection) -> None:
        """Keep official parameter names, values and ownership."""
        nn.Module.__init__(self)  # pylint: disable=non-parent-init-called
        self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps = module.hc_mult, module.hc_sinkhorn_iters, module.hc_eps
        self.input_norm = module.input_norm
        self.hc_fn, self.hc_base, self.hc_scale = module.hc_fn, module.hc_base, module.hc_scale
        self.train(module.training)

    def forward(self, hidden_streams: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Run the fused pre operator and preserve its residual-gradient output."""
        hidden, post, mix, residual = mhc_pre(
            hidden_streams.flatten(2), self.hc_fn, self.hc_scale, self.hc_base, self.hc_mult,
            sinkhorn_iters=self.hc_sinkhorn_iters, norm_eps=self.input_norm.eps, hc_eps=self.hc_eps)
        # Keep the pre operator's residual output in the graph: its backward
        # consumes the post gradient through grad_x_post.
        return post, mix, hidden, residual.unflatten(-1, (self.hc_mult, hidden.shape[-1]))


def _router_option(config: Xing4_0Config, names: tuple[str, ...], default: Any) -> Any:
    """Resolve a Xing4 router option, preferring the current configuration name."""
    for name in names:
        value = getattr(config, name, None)
        if value is not None:
            return value
    return default


class Xing4Router(Xing4_0TopkRouter):
    """Own Xing4 expert selection and balance the routes used in training."""

    def __init__(self, config: Xing4_0Config, source: Xing4_0TopkRouter, layer_idx: int) -> None:
        """Adopt the original router parameters and initialize training state."""
        super().__init__(config)
        self.weight = source.weight
        self.e_score_correction_bias = source.e_score_correction_bias.to(device=self.weight.device, dtype=torch.float32)
        self.input_jitter_eps = config.moe_input_jitter_eps
        self.group_score_topk = config.moe_router_group_score_topk
        self.force_expert_balance = config.moe_router_force_expert_balance
        self.is_hash_layer = layer_idx < min(config.moe_n_hash_layers, config.num_hidden_layers)
        if self.is_hash_layer:
            self.register_buffer("tid2eid", torch.empty(
                config.vocab_size, self.top_k, device=self.weight.device, dtype=torch.int32,
            ))
        self.fix_router = _router_option(
            config, ("moe_router_force_load_balancing", "fix_router", "router_fix_router"), False,
        )
        if not isinstance(self.fix_router, bool):
            raise ValueError("moe_router_force_load_balancing must be bool")
        for name, aliases in (
                ("aux_loss_coeff", (
                    "moe_aux_loss_coeff", "aux_loss_coeff", "router_aux_loss_coeff", "router_aux_loss_coef",
                )),
                ("expert_bias_update_rate", (
                    "moe_router_bias_update_rate", "expert_bias_update_rate", "router_bias_update_rate",
                ))):
            value = _router_option(config, aliases, 0.0)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                raise ValueError(f"{aliases[0]} must be finite and nonnegative")
            setattr(self, name, float(value))
        self.enable_expert_bias = (
            self.expert_bias_update_rate > 0 and not self.is_hash_layer
            and getattr(config, "moe_router_enable_expert_bias", True)
        )
        self.last_aux_loss = None
        self.router_ep_size = 1
        self.router_tp_mesh = None
        self.sequence_partition_groups = ()
        self.expert_bias_update_groups = None
        self.register_buffer("tokens_per_expert", torch.zeros(
            self.num_experts, dtype=torch.int64, device=self.weight.device,
        ), persistent=False)
        register_rebuildable_buffer(self, "tokens_per_expert", value=torch.zeros(
            self.num_experts, dtype=torch.int64, device="cpu",
        ))

    @property
    def bias(self) -> torch.Tensor:
        """Expose the checkpointed correction buffer used for balance updates."""
        return self.e_score_correction_bias

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        """Keep correction state FP32 during device and dtype conversion."""
        correction = self.e_score_correction_bias
        correction_grad = correction.grad

        def apply(tensor: torch.Tensor) -> torch.Tensor:
            """Preserve the original FP32 values if the requested conversion lowers precision."""
            converted = fn(tensor)
            if (tensor is not correction and tensor is not correction_grad) or converted.dtype == torch.float32:
                return converted
            return converted.float() if tensor.is_meta else tensor.to(device=converted.device, dtype=torch.float32)

        return super()._apply(apply, recurse=recurse)

    def _load_from_state_dict(self, state_dict: dict, prefix: str, local_metadata: dict, strict: bool,
                              missing_keys: list[str], unexpected_keys: list[str], error_msgs: list[str]) -> None:
        """Accept legacy checkpoints with transient forward load counts."""
        state_dict.pop(prefix + "_token_counts", None)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
        )

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Declare replicated router weights and bind existing statistics meshes."""
        return ParallelModuleSpec(
            protocol="moe.router.statistics", binding_kind="mesh",
            stages={"forward": ("hidden_states",)}, validate=validate_router_layout,
        )

    def bind_parallel(self, binding: ParallelBinding) -> None:
        """Bind source-token statistics independently of expert transport.

        Args:
            binding: Job-owned mesh resources for the ranks processing tokens.
        """
        mesh = binding.mesh_binding.mesh_context
        device_mesh = mesh.device_mesh
        names = tuple(device_mesh.mesh_dim_names or ()) if device_mesh is not None else ()
        tp_partitioned = mesh.sequence_parallel or mesh.ep_size > 1
        tp_mesh = device_mesh["tp"] if "tp" in names and tp_partitioned else None
        sequence_axes = [device_mesh["cp"]] if "cp" in names else []
        if tp_mesh is not None:
            sequence_axes.append(tp_mesh)
        sequence_groups = tuple(axis.get_group() for axis in sequence_axes if axis.size() > 1)
        dp_groups = tuple(device_mesh[name].get_group() for name in names
                          if name in ("dp", "dp_replicate", "dp_shard") and device_mesh[name].size() > 1)
        owners = binding.mesh_binding.axis_mesh("ep").size() if mesh.ep_size > 1 else 1
        if self.num_experts % owners:
            raise ValueError("router expert count must be divisible by the physical EP owner count")
        self.router_ep_size = owners
        self.router_tp_mesh = tp_mesh
        self.sequence_partition_groups = sequence_groups
        self.expert_bias_update_groups = dp_groups + sequence_groups

    def _select_experts(self, scores: torch.Tensor, token_ids: torch.Tensor | None) -> torch.Tensor:
        """Select learned experts or the model's explicit hash or balance policy."""
        if self.force_expert_balance:
            tokens = scores.shape[0]
            return torch.arange(tokens * self.top_k, device=scores.device).view(tokens, self.top_k) % self.num_experts
        if self.is_hash_layer:
            if token_ids is None:
                raise ValueError("Xing4 hash routing requires original token IDs")
            return self.tid2eid.index_select(0, token_ids.reshape(-1)).long()
        biased = scores + self.e_score_correction_bias
        if self.num_group:
            grouped = biased.unflatten(-1, (self.num_group, -1))
            group_scores = grouped.topk(self.group_score_topk, dim=-1).values.sum(dim=-1)
            keep = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(
                1, group_scores.topk(self.topk_group, dim=-1, sorted=False).indices, True)
            biased = grouped.masked_fill(~keep.unsqueeze(-1), float("-inf")).flatten(-2)
        return biased.topk(self.top_k, dim=-1, sorted=False).indices

    def forward(
        self, hidden_states: torch.Tensor, *, token_ids: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None, sequence_ids: torch.Tensor | None = None,
        num_sequences: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Xing4 weights and account for the final dispatched routes."""
        if self.is_hash_layer:
            token_ids = local_router_metadata(token_ids, hidden_states, self.router_tp_mesh)
        token_mask = local_router_metadata(token_mask, hidden_states, self.router_tp_mesh)
        sequence_ids = local_router_metadata(sequence_ids, hidden_states, self.router_tp_mesh)
        flat = hidden_states.reshape(-1, hidden_states.shape[-1]).float()
        if self.training and self.input_jitter_eps:
            flat = flat * (1.0 + (2.0 * torch.rand_like(flat) - 1.0) * self.input_jitter_eps)
        logits = F.linear(flat, self.weight.float())  # pylint: disable=not-callable
        scores = logits.sigmoid()
        indices = self._select_experts(scores, token_ids)
        weights = scores.gather(1, indices)
        if self.norm_topk_prob or self.is_hash_layer:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.routed_scaling_factor
        if self.fix_router:
            indices = balanced_expert_indices(indices, self.num_experts, self.router_ep_size)
        weights = self._apply_router_training(
            hidden_states, scores, weights, indices, token_mask, sequence_ids, num_sequences,
        )
        return logits, weights.to(hidden_states.dtype), indices

    def _apply_router_training(self, hidden: torch.Tensor, scores: torch.Tensor, weights: torch.Tensor,
                               indices: torch.Tensor, token_mask: torch.Tensor | None,
                               sequence_ids: torch.Tensor | None, num_sequences: int | None) -> torch.Tensor:
        """Attach auxiliary gradients and count the routes consumed by backward."""
        if token_mask is not None and (token_mask.shape != hidden.shape[:-1] or token_mask.dtype != torch.bool
                                       or token_mask.device != hidden.device):
            raise ValueError("token_mask must be boolean and match local token shape and device")
        self.last_aux_loss = None
        if self.training and self.aux_loss_coeff:
            valid = None if token_mask is None else token_mask.reshape(-1)
            auxiliary = self._sequence_auxiliary(hidden, scores, indices, valid, sequence_ids, num_sequences)
            self.last_aux_loss = auxiliary.detach()
            weights = aux_loss_auto_scale(weights, auxiliary * self.aux_loss_coeff)
        if self.training and self.enable_expert_bias:
            weights = accumulate_router_load(weights, indices, token_mask, self.tokens_per_expert)
        return weights

    def _sequence_auxiliary(self, hidden: torch.Tensor, scores: torch.Tensor, indices: torch.Tensor,
                            valid: torch.Tensor | None, sequence_ids: torch.Tensor | None,
                            num_sequences: int | None) -> torch.Tensor:
        """Resolve token ownership and evaluate sequence load balancing."""
        if sequence_ids is None:
            num_sequences = prod(hidden.shape[:-2])
            sequence_ids = torch.arange(num_sequences, device=hidden.device).repeat_interleave(hidden.shape[-2])
            num_sequences = max(1, num_sequences)
        elif (sequence_ids.shape != hidden.shape[:-1] or sequence_ids.dtype != torch.int64
              or sequence_ids.device != hidden.device or num_sequences is None):
            raise ValueError("sequence_ids must be local int64 token metadata with num_sequences")
        return sequence_load_balancing_loss(
            scores, indices, sequence_ids.reshape(-1), num_sequences, valid, self.sequence_partition_groups,
        )

    @torch.no_grad()
    def update_expert_bias(self, lr: float | None = None, num_recomputations: int = 1) -> None:
        """Update the correction bias and reset the consumed backward counts.

        Args:
            lr: Optional override for the configured update rate.
            num_recomputations: Compatibility argument for the monitoring callback.
        """
        del num_recomputations
        rate = self.expert_bias_update_rate if lr is None else lr
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not isfinite(rate) or rate < 0:
            raise ValueError("lr must be finite and nonnegative")
        if self.enable_expert_bias:
            update_router_bias(self.bias, self.tokens_per_expert, float(rate))
        self.tokens_per_expert.zero_()


class Xing4MoE(nn.Module):
    """Assemble the model's router, grouped-expert family and shared MLP."""

    def __init__(self, config: Any, source: Xing4_0MoE, layer_idx: int) -> None:
        """Build the canonical expert layout for both Engram settings."""
        super().__init__()
        # Keep a replaceable source for the recipe's GroupedExperts family rule.
        self.experts = GroupedExpertsModule(config=GroupedExpertsConfig(
            num_experts=config.n_routed_experts, hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size, routing_weight_mode="output",
            init_method_std=config.initializer_range, num_layers=config.num_hidden_layers,
        ))
        self.gate = Xing4Router(config, source.gate, layer_idx)
        self.shared_experts = source.shared_experts

    def forward(
        self, hidden_states: torch.Tensor, *, token_ids: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None, sequence_ids: torch.Tensor | None = None,
        num_sequences: int | None = None,
    ) -> torch.Tensor:
        """Dispatch the final routes through the selected family member."""
        _, weights, indices = self.gate(
            hidden_states, token_ids=token_ids, token_mask=token_mask,
            sequence_ids=sequence_ids, num_sequences=num_sequences,
        )
        return self.experts(hidden_states, indices, weights) + self.shared_experts(hidden_states)



class Xing4DecoderLayer(Xing4_0DecoderLayer):
    """Install the high-performance blocks around the official decoder weights."""

    def __init__(self, config: Any, layer_idx: int, *, enable_hyper_connections: bool,
                 source: nn.Module | None = None) -> None:
        """Apply the recipe's norm and scaling values, then adopt the shared modules."""
        nn.Module.__init__(self)  # pylint: disable=non-parent-init-called
        source = Xing4_0DecoderLayer(config, layer_idx) if source is None else source
        self.hidden_size = source.hidden_size
        self.enable_hyper_connections = enable_hyper_connections
        self.layer_idx = layer_idx
        self.residual_mode = (config.residual_mode if layer_idx < config.num_hidden_layers
                              else config.mtp_residual_mode)
        self.self_attn = build_attention(config, layer_idx, source.self_attn)
        self.attention_type = self.self_attn.attention_type
        self.attn_res_block_size = config.attn_res_block_size
        self.fp32_residual_connection = bool(getattr(config, "fp32_residual_connection", False))
        compute_dtype = getattr(config, "compute_dtype", None)
        self.branch_compute_dtype = getattr(torch, compute_dtype) if isinstance(compute_dtype, str) else compute_dtype
        if self.residual_mode == "attn_res":
            arguments = (config.hidden_size, config.rms_norm_eps, config.attn_res_backend, config.initializer_range,
                         config.attn_res_recompute)
            self.attention_residual = Xing4AttentionResidual(*arguments)
            self.mlp_residual = Xing4AttentionResidual(*arguments)
        # Dense layers keep the official MLP; the recipe replaces it with the shared SwiGLUMLP.
        self.mlp = Xing4MoE(config, source.mlp, layer_idx) if isinstance(source.mlp, Xing4_0MoE) else source.mlp
        self.input_layernorm = source.input_layernorm
        self.post_attention_layernorm = source.post_attention_layernorm
        if self.enable_hyper_connections:
            source.attn_hc.input_norm.eps = source.ffn_hc.input_norm.eps = config.mhc_layernorm_epsilon
            self.attn_hc = Xing4FusedHyperConnection(source.attn_hc)
            self.ffn_hc = Xing4FusedHyperConnection(source.ffn_hc)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None,
                position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                residual_history: torch.Tensor | None = None,
                engram_input_ids: torch.Tensor | None = None, engram_segment_starts: torch.Tensor | None = None,
                engram_token_mask: torch.Tensor | None = None,
                moe_routing: Mapping[str, Any] | None = None, **kwargs: Any) -> Any:
        """Apply Engram to the current residual stream before attention."""
        if hasattr(self, "engram"):
            if engram_input_ids is None:
                raise ValueError("Xing4 Engram requires original input_ids for lookup")
            streams = hidden_states if self.enable_hyper_connections else hidden_states.unsqueeze(2)
            streams = self.engram(streams, engram_input_ids, engram_segment_starts, engram_token_mask)
            hidden_states = streams if self.enable_hyper_connections else streams.squeeze(2)
        if self.residual_mode == "attn_res":
            if residual_history is None:
                raise ValueError("AttnRes decoder requires per-forward residual_history")
            return self._forward_attn_res(
                hidden_states, residual_history, position_embeddings, attention_mask, kwargs, moe_routing,
            )
        if not self.enable_hyper_connections:
            output = self._attention(hidden_states=self.input_layernorm(hidden_states),
                                    position_embeddings=position_embeddings, attention_mask=attention_mask, **kwargs)
            hidden_states = hidden_states + output
            return hidden_states + self._feed_forward(self.post_attention_layernorm(hidden_states), moe_routing)
        post, mix, collapsed, residual = self.attn_hc(hidden_states)
        output = self._attention(hidden_states=self.input_layernorm(collapsed),
                                position_embeddings=position_embeddings, attention_mask=attention_mask, **kwargs)
        hidden_states = self._post(output, residual, post, mix)
        post, mix, collapsed, residual = self.ffn_hc(hidden_states)
        output = self._feed_forward(self.post_attention_layernorm(collapsed), moe_routing)
        return self._post(output, residual, post, mix)

    def _feed_forward(self, hidden: torch.Tensor, routing: Mapping[str, Any] | None) -> torch.Tensor:
        """Forward token metadata only to routed layers."""
        if isinstance(self.mlp, Xing4MoE):
            return self.mlp(hidden, **(routing or {}))
        return self.mlp(hidden)

    def _attention(self, **kwargs: Any) -> torch.Tensor:
        # Both MLA paths use global causal/packed lengths. The HF mask describes only the local tokens.
        if self.attention_type == "mla" and self.self_attn.backend == "cann":
            kwargs["attention_mask"] = None
        result = self.self_attn(**kwargs)
        return result if isinstance(result, torch.Tensor) else result[0]

    def _forward_attn_res(self, prefix: torch.Tensor, history: torch.Tensor,
                          positions: Any, mask: torch.Tensor | None, kwargs: dict[str, Any],
                          moe_routing: Mapping[str, Any] | None) -> tuple:
        if self.fp32_residual_connection:
            prefix, history = prefix.float(), history.float()
        attention_input = self.attention_residual(prefix, history) if history.shape[2] else prefix
        boundary = self.layer_idx % self.attn_res_block_size == 0
        if boundary:
            history = torch.cat((history, prefix.unsqueeze(2)), dim=2)
        output = self._attention(hidden_states=self.input_layernorm(attention_input).to(self.branch_compute_dtype),
                                 position_embeddings=positions, attention_mask=mask, **kwargs)
        if self.fp32_residual_connection:
            output = output.float()
        prefix = output if boundary else prefix + output
        mlp_input = self.mlp_residual(prefix, history)
        branch_input = self.post_attention_layernorm(mlp_input).to(self.branch_compute_dtype)
        return prefix + self._feed_forward(branch_input, moe_routing), history

    @staticmethod
    def _post(output: torch.Tensor, residual: torch.Tensor,
              post: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
        """Convert destination-by-source mixing to the shared post layout."""
        streams = residual.shape[2]
        result = mhc_post(output, residual.flatten(2), post, mix.transpose(-1, -2).contiguous(), streams)
        return result.unflatten(-1, (streams, output.shape[-1]))


@torch.no_grad()
def _init_training_weights(owner: Xing4_0PreTrainedModel, module: nn.Module) -> None:
    """Initialize training replacements through their actual tensor attributes.

    The official HyperConnection initializer uses ``fn/base/scale`` instead
    of ``hc_*``; shared norms/experts and router counters also need handling.
    Preserve HF's per-tensor initialization guards for already loaded state.
    """
    if isinstance(module, Xing4ForCausalLM) and module._expected_architecture is not None:
        module._architecture_fingerprint.copy_(torch.tensor(
            list(module._expected_architecture), dtype=torch.uint8, device=module._architecture_fingerprint.device))
    if isinstance(module, Xing4_0HyperConnection):
        nn.init.normal_(module.hc_fn, mean=0.0, std=1e-4)
        # Fill DTensor shards directly while preserving HF's loaded-tensor guard.
        if not getattr(module.hc_scale, "_is_hf_initialized", False):
            module.hc_scale.fill_(owner.config.mhc_init_gating_factor)
        nn.init.zeros_(module.hc_base)
    elif isinstance(module, Xing4AttentionResidual):
        module.reset_parameters()
    elif isinstance(module, KimiDeltaAttentionModule):
        if not getattr(module.A_log, "_is_hf_initialized", False):
            module.A_log.copy_(torch.empty_like(module.A_log).uniform_(1, 16).log())
        if not getattr(module.dt_bias, "_is_hf_initialized", False):
            nn.init.zeros_(module.dt_bias)
    elif isinstance(module, nn.Conv1d):
        if not getattr(module.weight, "_is_hf_initialized", False):
            module.reset_parameters()
    elif isinstance(module, (RMSNormModule, KimiRMSNormGated)):
        nn.init.ones_(module.weight)
    elif isinstance(module, (GroupedExpertsModule, EngramModule)):
        module.reset_parameters()
    else:
        Xing4_0PreTrainedModel._init_weights(owner, module)
        if isinstance(module, Xing4Router):
            nn.init.zeros_(module.tokens_per_expert)
            if module.is_hash_layer and not getattr(module.tid2eid, "_is_hf_initialized", False):
                # Match the deterministic fresh-table fallback; checkpoints restore their own table.
                ids = torch.arange(module.tid2eid.shape[0], device=module.tid2eid.device, dtype=module.tid2eid.dtype)
                for index in range(module.top_k):
                    module.tid2eid[:, index].copy_((ids + index) % module.num_experts)


class Xing4Model(Xing4_0Model):
    """Use the HF backbone with optional hyper-connections for training."""

    config_class = Xing4_0Config
    _init_weights = _init_training_weights
    _supports_attention_backend = False

    def __init__(self, config: Any) -> None:
        """Reuse the HF backbone and register RoPE tables for post-sharding materialization."""
        engram_assets = load_engram_assets(config)
        super().__init__(config)
        self.sequence_group = None
        self.layers = nn.ModuleList(
            Xing4DecoderLayer(config, index, enable_hyper_connections=config.enable_hyper_connections, source=layer)
            for index, layer in enumerate(self.layers)
        )
        if config.residual_mode == "attn_res":
            self.output_residual = Xing4AttentionResidual(
                config.hidden_size, config.rms_norm_eps, config.attn_res_backend, config.initializer_range,
                recompute=config.attn_res_recompute)
        if engram_assets is not None:
            source_ids = getattr(config, "engram_source_layers", range(len(self.layers)))
            layers_by_source = dict(zip(source_ids, self.layers, strict=True))
            for layer_id, rows in zip(engram_assets["layer_ids"], engram_assets["padded_num_embeddings"], strict=True):
                if layer_id in layers_by_source:
                    engram = EngramModule(config=SimpleNamespace(
                        assets=engram_assets, layer_id=layer_id, hidden_size=config.hidden_size,
                        hc_mult=config.hc_mult if config.enable_hyper_connections else 1,
                        embedding_dim=engram_assets["head_dim"], eps=config.rms_norm_eps,
                        padded_num_embeddings=rows, clamp_value=1e-6,
                    ))
                    # The Host family reads its limits from the source module during replacement.
                    for name, default in ENGRAM_HOST_BUDGET_DEFAULTS.items():
                        setattr(engram, name, getattr(config, name, default))
                    layers_by_source[layer_id].engram = engram
        rotary = self.rotary_emb
        rope_init_fn = (rotary.compute_default_rope_parameters if rotary.rope_type == "default"
                        else ROPE_INIT_FUNCTIONS[rotary.rope_type])
        with torch.device("cpu"):
            frequencies, rotary.attention_scaling = rope_init_fn(config, device="cpu")
        for name in ("inv_freq", "original_inv_freq"):
            register_rebuildable_buffer(rotary, name, value=frequencies)
        self.post_init()

    def forward(self, input_ids: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None,
                position_ids: torch.Tensor | None = None, past_key_values: Any = None,
                inputs_embeds: torch.Tensor | None = None, use_cache: bool | None = None,
                engram_input_ids: torch.Tensor | None = None, engram_segment_starts: torch.Tensor | None = None,
                engram_token_mask: torch.Tensor | None = None, **kwargs: Any) -> BaseModelOutputWithPast:
        """Run the backbone for training.

        The plain residual path keeps three-dimensional hidden states and
        requires causal attention without an explicit mask or KV cache.
        """
        if input_ids is not None:
            kwargs.setdefault("moe_routing", {"token_ids": input_ids})
        if getattr(self.config, "engram_assets_path", None):
            if use_cache or past_key_values is not None:
                raise ValueError("Xing4 Engram training requires complete sequences without KV cache")
            kwargs.update(engram_input_ids=input_ids if engram_input_ids is None else engram_input_ids,
                          engram_segment_starts=engram_segment_starts, engram_token_mask=engram_token_mask)
        if self.config.enable_hyper_connections and all(
                layer.attention_type == "mla" and layer.self_attn.backend == "cann" for layer in self.layers):
            return super().forward(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                                   past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                                   use_cache=use_cache, **kwargs)
        if attention_mask is not None or use_cache or past_key_values is not None:
            raise ValueError("Xing4 training does not support attention masks or KV cache")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if position_ids is None:
            position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)
        history = hidden_states.new_empty(*hidden_states.shape[:2], 0, hidden_states.shape[-1])
        if self.config.enable_hyper_connections:
            hidden_states = hidden_states.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()
        for layer in self.layers:
            if self.config.residual_mode == "attn_res":
                hidden_states, history = layer(
                    hidden_states, residual_history=history, position_embeddings=position_embeddings,
                    position_ids=position_ids, **kwargs)
            else:
                hidden_states = layer(hidden_states, position_embeddings=position_embeddings,
                                      position_ids=position_ids, **kwargs)
        if self.config.enable_hyper_connections:
            hidden_states = hidden_states.mean(dim=2)
        elif self.config.residual_mode == "attn_res":
            hidden_states = self.output_residual(hidden_states, history)
        normalized = self.norm(hidden_states)
        if self.config.residual_mode == "attn_res":
            compute_dtype = getattr(self.config, "compute_dtype", None)
            compute_dtype = getattr(torch, compute_dtype) if isinstance(compute_dtype, str) else compute_dtype
            normalized = normalized.to(compute_dtype)
        return BaseModelOutputWithPast(last_hidden_state=normalized)

    def shift_tokens(self, tokens: torch.Tensor, pad_value: int) -> torch.Tensor:
        """Shift contiguous CP rows left, padding only the global sequence tail.

        Repeating the one-token exchange handles MTP depths beyond a shard's
        length. Only token IDs or labels are exchanged, without autograd state.
        """
        group = self.sequence_group
        if group is None:
            return F.pad(tokens[:, 1:], (0, 1), value=pad_value)
        rank, size = dist.get_rank(group), dist.get_world_size(group)
        first = gather_counts_via_all_gather(tokens[:, 0].contiguous(), group, size)
        tail = first[rank + 1] if rank + 1 < size else torch.full_like(first[0], pad_value)
        return torch.cat((tokens[:, 1:], tail.unsqueeze(1)), dim=1)

    def mean_loss(self, loss_sum: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
        """Average one prediction depth over its CP shards.

        Each MTP depth has its own valid-token count. Trainer still applies
        foundation-token weights across microbatches and DP/CP replicas; the
        differentiable sum joins those weights without repeating its normalization.
        """
        group = self.sequence_group
        if group is None:
            return loss_sum / count.clamp_min(1)
        global_count = count.clone()
        dist.all_reduce(global_count, group=group)
        return differentiable_all_reduce(loss_sum, "sum", group) / global_count.clamp_min(1)


class Xing4MTPBlock(Xing4DecoderLayer):
    """Apply the configured MTP residual policy to the block's 3-D input."""

    def __init__(self, config: Any, layer_idx: int) -> None:
        """Use the HF decoder selected for this MTP depth."""
        super().__init__(config, layer_idx, enable_hyper_connections=config.mtp_enable_hyper_connections)
        self.hc_mult = config.hc_mult
        if self.residual_mode == "attn_res":
            self.layer_idx = 0
            self.output_residual = Xing4AttentionResidual(
                config.hidden_size, config.rms_norm_eps, config.attn_res_backend, config.initializer_range,
                recompute=config.attn_res_recompute)

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Keep MTP depth state independent from the backbone and other depths."""
        if self.residual_mode == "attn_res":
            history = hidden_states.new_empty(*hidden_states.shape[:2], 0, hidden_states.shape[-1])
            prefix, history = super().forward(hidden_states, residual_history=history, **kwargs)
            return self.output_residual(prefix, history).to(self.branch_compute_dtype)
        if not self.enable_hyper_connections:
            return super().forward(hidden_states, **kwargs)
        streams = hidden_states.unsqueeze(2).expand(-1, -1, self.hc_mult, -1).contiguous()
        return super().forward(streams, **kwargs).mean(dim=2)


class Xing4ForCausalLM(Xing4_0ForCausalLM):
    """Add teacher-forced LM/MTP losses to the official causal language model."""

    config_class = Xing4_0Config
    _init_weights = _init_training_weights
    _no_split_modules = ["Xing4DecoderLayer", "MTPLayer"]
    _keys_to_ignore_on_load_unexpected = None
    _can_record_outputs = None
    _supports_flash_attn = False
    _supports_flex_attn = False
    _supports_attention_backend = False

    def __init__(self, config: Any) -> None:
        """Build the training backbone and the configured MTP depths."""
        Xing4_0PreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        compute_dtype = getattr(config, "compute_dtype", None)
        self.embedding_compute_dtype = (getattr(torch, compute_dtype)
                                        if isinstance(compute_dtype, str) else compute_dtype)
        self.model = Xing4Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.mtp = build_mtp(config.num_nextn_predict_layers, layer_factory=lambda depth: MTPLayer(
            config.hidden_size, Xing4MTPBlock(config, config.num_hidden_layers + depth),
            norm_factory=partial(Xing4_0RMSNorm, eps=config.rms_norm_eps)))
        if self.mtp is not None:
            self.mtp.gradient_checkpointing = False
        self._expected_architecture = architecture_fingerprint(config)
        if self._expected_architecture is not None:
            self.register_buffer("_architecture_fingerprint", torch.tensor(
                list(self._expected_architecture), dtype=torch.uint8), persistent=True)
        self.post_init()

    def _validate_checkpoint_architecture(self, state_dict: Mapping[str, Any]) -> None:
        """Validate semantics independently of the native or FSDP copying implementation."""
        saved = state_dict.get("_architecture_fingerprint")
        expected = self._expected_architecture
        if saved is not None and hasattr(saved, "to_local"):
            saved = saved.to_local()
        if expected is not None:
            if saved is None or bytes(saved.detach().cpu().tolist()) != expected:
                raise ValueError("Xing4 checkpoint architecture differs; explicit architecture migration is required")
        elif saved is not None:
            raise ValueError("A heterogeneous/AttnRes checkpoint cannot resume into legacy Xing4")

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False) -> Any:
        """Reject architecture migrations even when tensor names and shapes agree."""
        self._validate_checkpoint_architecture(state_dict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    @classmethod
    def from_config(cls, config: Any, **kwargs: Any) -> "Xing4ForCausalLM":
        """Construct through the shared custom-model builder contract."""
        del kwargs
        return cls(config)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None,
                shift_labels: torch.Tensor | None = None, position_ids: torch.Tensor | None = None,
                attention_mask: torch.Tensor | None = None, use_cache: bool = False,
                engram_segment_starts: torch.Tensor | None = None,
                engram_token_mask: torch.Tensor | None = None,
                moe_token_mask: torch.Tensor | None = None, moe_sequence_ids: torch.Tensor | None = None,
                moe_num_sequences: int | None = None) -> ModelOutput:
        """Return LM/MTP losses with optional CP-local router masks and packed IDs."""
        del labels
        if attention_mask is not None or use_cache:
            raise ValueError("Xing4 trains causal sequences without attention masks or KV cache")
        if shift_labels is None or shift_labels.shape != input_ids.shape:
            raise ValueError("Xing4 training requires shift_labels aligned to input_ids")
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        routing = {"token_ids": input_ids, "token_mask": moe_token_mask,
                   "sequence_ids": moe_sequence_ids, "num_sequences": moe_num_sequences}
        embeddings = self.model.embed_tokens(input_ids).to(dtype=self.embedding_compute_dtype)
        hidden = self.model(
            inputs_embeds=embeddings, position_ids=position_ids, use_cache=False, engram_input_ids=input_ids,
            engram_segment_starts=engram_segment_starts, engram_token_mask=engram_token_mask, moe_routing=routing,
        ).last_hidden_state
        targets = shift_labels.masked_fill(shift_labels < 0, IGNORE_INDEX)
        losses = {"foundation_loss": self._cross_entropy(hidden, targets)}
        if self.mtp is not None:
            position_embeddings = self.model.rotary_emb(hidden, position_ids)
            losses["foundation_loss/mtp"] = self._mtp_loss(hidden, input_ids, targets, position_embeddings, routing)
        return ModelOutput(loss=losses)

    def _mtp_loss(self, hidden: torch.Tensor, input_ids: torch.Tensor, targets: torch.Tensor,
                  position_embeddings: tuple[torch.Tensor, torch.Tensor],
                  routing: Mapping[str, Any] | None = None) -> torch.Tensor:
        """Return ``mtp_loss_factor / D * sum_k CE_k``, where depth ``k`` predicts ``k`` tokens further.

        Inputs and targets shift left by one token per depth without wrapping.
        """
        total = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for layer in self.mtp.layers:
            input_ids = self.model.shift_tokens(input_ids, 0)
            targets = self.model.shift_tokens(targets, IGNORE_INDEX)
            embeddings = self.model.embed_tokens(input_ids).to(dtype=self.embedding_compute_dtype)
            hidden = layer(hidden, embeddings, position_embeddings=position_embeddings, moe_routing=routing)
            total = total + self._cross_entropy(hidden, targets)
        return total * (self.config.mtp_loss_factor / len(self.mtp.layers))

    def _cross_entropy(self, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return the LM-head cross entropy averaged over the non-ignored targets.

        A head holding the whole vocabulary uses the chunked cross entropy, which never
        materializes the sequence's logits. A tensor-parallel head runs as a module, so its
        sharding plan gathers the logits or, under loss parallelism, keeps them
        vocabulary-sharded for the ``loss_function`` the Trainer installs.
        """
        count = targets.ne(IGNORE_INDEX).sum()
        weight = self.lm_head.weight
        if getattr(weight, "placements", None) is None and weight.shape[0] == self.config.vocab_size:
            loss_sum = chunked_cross_entropy(hidden, targets, weight,
                                             chunk_size=self.config.chunk_loss_size, ignore_index=IGNORE_INDEX)
        else:
            loss_sum = self.loss_function(self.lm_head(hidden), None, self.config.vocab_size, num_items_in_batch=1,
                                          ignore_index=IGNORE_INDEX, shift_labels=targets)
        return self.model.mean_loss(loss_sum, count)


def create_config(config: dict[str, Any]) -> Xing4_0Config:
    """Map training aliases to HF fields, preferring an explicit HF value.

    Args:
        config: Model fields supplied by the training recipe.

    Returns:
        The bundled HF configuration carrying HP training options.

    Raises:
        ValueError: If the recipe selects semantics the shared components do not implement.
    """
    values = dict(config)
    if "use_pad_tokens" in values:
        raise ValueError("Xing4 uses native empty-expert handling; remove use_pad_tokens from the model config")
    storage_backend = values.setdefault("engram_storage_backend", "device")
    if storage_backend not in ("device", "host"):
        raise ValueError("engram_storage_backend must be 'device' or 'host'")
    if storage_backend == "host" and not values.get("engram_assets_path"):
        raise ValueError("Host Engram requires engram_assets_path")
    for name, default in ENGRAM_HOST_BUDGET_DEFAULTS.items():
        value = values.get(name, default)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    for alias, field in (("num_residual_streams", "hc_mult"), ("mhc_sinkhorn_iterations", "hc_sinkhorn_iters"),
                         ("router_jitter_noise", "moe_input_jitter_eps")):
        if alias in values:
            values.setdefault(field, values.pop(alias))
    values.setdefault("moe_input_jitter_eps", 0.0)
    values.setdefault("attention_softmax_scale", None)
    values.setdefault("use_cache", False)
    values.setdefault("moe_n_hash_layers", 0)
    values.setdefault("moe_router_group_score_topk", 2)
    values.setdefault("moe_router_force_expert_balance", False)
    normalize_architecture(values)
    unsupported = sorted(name for name, required in _REQUIRED_OPTIONS.items()
                         if values.setdefault(name, required) != required)
    if unsupported:
        raise ValueError(f"Xing4 training implements one fixed recipe; unsupported options: {unsupported}")
    values.update(architectures=["Xing4ForCausalLM"])
    return Xing4_0Config(**values)


def _bind_checkpoint_validation(model: Xing4ForCausalLM) -> None:
    """Keep model-owned identity checks outside FSDP's direct local-shard loader."""
    load = model.load_state_dict

    def checked_load(state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False) -> Any:
        """Validate identity before the selected loader copies local tensors."""
        model._validate_checkpoint_architecture(state_dict)  # pylint: disable=protected-access
        return load(state_dict, strict=strict, assign=assign)

    model.load_state_dict = checked_load


def build_model(
    *,
    config: dict[str, Any] | None = None,
    config_path: str | None = None,
    layer_indices: list[int] | None = None,
    **options: Any,
) -> PreTrainedModel:
    """Build and parallelize the model without loading weights.

    The Trainer restores the converted training checkpoint afterwards, by the
    model's own tensor names.

    Args:
        config: Inline model configuration or training overrides for config_path.
        config_path: Local Xing4 JSON file or model directory.
        layer_indices: Ordered source-layer indices for a JSON validation crop.
        **options: Construction options the Trainer passes to the shared builder.

    Returns:
        The constructed, parallelized model.

    Raises:
        ValueError: Router bias initialization is not FP32.
    """
    # The sign-updated router bias needs FP32 storage; FSDP compute dtype only
    # applies to parameters. An unset init dtype leaves the Torch default intact.
    init_dtype = options.get("model_init_dtype")
    if init_dtype not in (None, "float32") or (init_dtype is None and torch.get_default_dtype() != torch.float32):
        raise ValueError(
            "Xing4 requires model_init_dtype='float32', or unset with torch.get_default_dtype() == torch.float32"
        )
    if config_path is not None:
        config = load_xing4_config(config_path, config, layer_indices)
    elif config is None or layer_indices is not None:
        raise ValueError("Xing4 requires config or config_path. layer_indices requires config_path.")
    model_config = create_config(config)
    setup = options.get("distributed_setup")
    if not model_config.enable_hyper_connections and setup is not None and setup.strategy_config is not None:
        # Disabled mHC blocks have no parameters for the recipe's precision rules.
        strategy = setup.strategy_config
        precision = strategy.mix_precision
        custom_params = {name: dtype for name, dtype in precision.custom_params.items()
                         if name not in ("*.attn_hc.*", "*.ffn_hc.*")}
        setup = replace(
            setup, strategy_config=replace(strategy, mix_precision=replace(precision, custom_params=custom_params))
        )
    if setup is not None:
        options["distributed_setup"] = setup
    model = HyperAutoModelForCausalLM.from_config(model_config, **options)
    _bind_checkpoint_validation(model)
    mesh = getattr(options.get("distributed_setup"), "mesh_context", None)
    if mesh is not None:
        cp_group = mesh.cp_mesh.get_group() if mesh.cp_size > 1 else None
        binding = ParallelBinding(MeshBinding(mesh))
        # Differentiable SUM also sums AUX gradients over the sequence groups.
        # Source-layout FSDP averages CP; LP keeps a TP sum that AUX divides out.
        tp_replicas = mesh.tp_size if mesh.loss_parallel else 1
        for module in model.modules():
            if isinstance(module, Xing4Model):
                module.sequence_group = cp_group
            elif isinstance(module, Xing4Router):
                # Native routers do not pass through the generic Gate factory.
                module.bind_parallel(binding)
                module.aux_loss_coeff /= tp_replicas
    return model
