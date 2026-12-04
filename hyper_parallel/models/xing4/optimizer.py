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
"""Xing4 optimizer groups, logical Muon views, and post-step QK clipping."""

# pylint: disable=forbidden-backend-import

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from hyper_parallel.components.modules.engram import EngramModule
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.components.optim.builders import Muon
from hyper_parallel.core.activation_memory.wrapper import ActivationWrapper
from hyper_parallel.core.dtensor.dtensor import DTensor, distribute_tensor
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.models.xing4.components.engram_optimizer import Xing4EngramOptimizer
from hyper_parallel.models.xing4.components.muon_layout import Xing4MuonLayout

__all__ = ["build_optimizer", "clip_qk"]


def _muon_layout_options(model: nn.Module, attention: Sequence[nn.Module], layout: str,
                         headwise: bool) -> dict[str, Any]:
    """Select logical-matrix callbacks for a supported Xing4 layout.

    Args:
        model: Model providing the projection dimensions.
        attention: Dense or sparse MLA modules after recipe replacements.
        layout: Whole-matrix or MindFormers logical-matrix grouping.
        headwise: Whether each Q/KV logical matrix is subdivided by head.

    Returns:
        Framework Muon callback options, empty for native grouping without head subdivision.

    Raises:
        ValueError: If the layout is unknown or requires missing fused projections.
    """
    if layout not in ("native", "mindformers_pynative"):
        raise ValueError(f"Unknown Xing4 Muon layout: {layout!r}")
    if not isinstance(headwise, bool):
        raise ValueError("muon_headwise must be a bool")
    if layout == "native" and not headwise:
        return {}
    if layout == "mindformers_pynative" and any(not hasattr(module, "linear_qkv") for module in attention):
        raise ValueError("The MindFormers logical Muon layout requires fused MLA projections")
    matrix_layout = Xing4MuonLayout.from_config(model.config, base_layout=layout, headwise=headwise)
    return {"reshape_fn": matrix_layout.reshape_fn, "ns_transform_fn": matrix_layout.ns_transform_fn}


def build_optimizer(*, model: nn.Module, muon_config: dict[str, Any], adamw_config: dict[str, Any],
                    qk_clip_threshold: float = 0.0, muon_layout: str = "native",
                    muon_headwise: bool = False,
                    excluded_param_ids: Sequence[int] = ()) -> Muon | Xing4EngramOptimizer:
    """Build the Xing4 optimizer with optional Engram groups and QK clipping.

    ``native`` uses whole matrices; ``mindformers_pynative`` uses logical
    matrix callbacks and requires fused linear_qkv attention. Independently,
    ``muon_headwise`` subdivides each Q/KV logical matrix by attention head.
    AdamW excludes one-dimensional parameters and biases from decay. A zero threshold disables
    QK clipping. With clipping enabled, both MLA up-projections must be
    trainable Muon parameters; optimizer-state swap does not support their hook.

    Args:
        model: Model after recipe module replacements.
        muon_config: Framework Muon options.
        adamw_config: Fallback AdamW options.
        qk_clip_threshold: Maximum allowed per-head attention logit.
        muon_layout: ``native`` or ``mindformers_pynative`` base grouping.
        muon_headwise: Whether each Q/KV logical matrix is subdivided by head.
        excluded_param_ids: Host tables managed by the external-state optimizer.

    Returns:
        The framework optimizer builder.

    Raises:
        ValueError: If the layout or its projection ownership is incompatible.
    """
    options = dict(muon_config)
    attention = [module for module in model.modules()
                 if not isinstance(module, ActivationWrapper)
                 and getattr(module, "attention_type", "mla") in ("mla", "dsa")
                 and hasattr(module, "q_b_proj") and hasattr(module, "kv_b_proj")]
    options.update(_muon_layout_options(model, attention, muon_layout, muon_headwise))
    # The AdamW grouping matches name fragments; full names select exactly the 1-D parameters.
    no_decay = ["bias", *(name for name, parameter in model.named_parameters() if parameter.ndim == 1)]
    has_engram = any(isinstance(module, EngramModule) for module in model.modules())
    optimizer_cls = Xing4EngramOptimizer if has_engram else Muon
    builder = optimizer_cls(muon_config=options, adamw_config=dict(adamw_config), model=model,
                            excluded_param_ids=excluded_param_ids,
                            no_decay_params=no_decay, extra_adamw_name_keywords=[
                                "q_conv1d", "k_conv1d", "v_conv1d", "attention_residual.projection",
                                "mlp_residual.projection", "output_residual.projection"])
    if qk_clip_threshold > 0:
        muon = builder.get_optimizer().optimizers_dict.get("muon")
        if muon is None:
            raise ValueError("QK clipping requires Muon")
        owned = {id(parameter) for group in muon.param_groups for parameter in group["params"]}
        if not attention or any(
                not projection.weight.requires_grad or id(projection.weight) not in owned
                for module in attention for projection in (module.q_b_proj, module.kv_b_proj)):
            raise ValueError("QK clipping requires trainable q_b_proj and kv_b_proj weights owned by Muon")
        for module in attention:
            module.record_logit_maxima = True
        # The FP32 main-weight wrapper copies model weights back after the leaf step.
        muon.register_step_post_hook(
            lambda _optimizer, _args, _kwargs: clip_qk(attention, qk_clip_threshold)
        )
    return builder


@torch.no_grad()
def clip_qk(attention: Sequence[nn.Module], threshold: float) -> None:
    """Reduce head maxima globally, scale projection rows, and clear recorded maxima.

    For s = threshold / max(maximum, threshold), Q no-RoPE and K rows use
    sqrt(s), Q RoPE rows use s, and V rows are unchanged. All ranks must
    provide the same modules and global-head ordering for the MAX reduction.

    Args:
        attention: Dense or sparse MLA modules that recorded maxima during forward.
        threshold: Positive target maximum.

    Raises:
        ValueError: If a TP shard does not own contiguous complete heads.
    """
    maxima, offsets = zip(*(_place_head_maxima(module, module.max_logits) for module in attention))
    flat = torch.cat(maxima)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(flat, op=dist.ReduceOp.MAX)
    for module, offset, maximum in zip(attention, offsets, flat.split([maximum.numel() for maximum in maxima])):
        scale = threshold / maximum.clamp_min(threshold)
        _scale_head_rows(module.q_b_proj.weight, scale, module.qk_nope_head_dim, scale, module.qk_rope_head_dim, offset)
        _scale_head_rows(module.kv_b_proj.weight, scale, module.qk_nope_head_dim, torch.ones_like(scale),
                         module.v_head_dim, offset)
        module.max_logits = None


def _place_head_maxima(module: nn.Module, maximum: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Place TP-local maxima at their logical head IDs before the replica MAX."""
    weight = module.q_b_proj.weight
    main = getattr(weight, "main_param", None)
    tensor = weight if main is None else main
    rows = tensor.shape[0]
    mesh, placements = None, ()
    if isinstance(tensor, DTensor):
        mesh, placements = tensor.device_mesh, tensor.placements
    else:
        info = get_family_build_info(module)
        if info is not None and info.layout is not None:
            rows = info.layout.parameter_shapes["q_b_proj.weight"][0]
            placements, mesh = info.layout.source_shard_info.get("q_b_proj.weight", ((), None))
    heads = rows // (module.qk_nope_head_dim + module.qk_rope_head_dim)
    names = (mesh.mesh_dim_names or ()) if mesh is not None else ()
    tp = names.index("tp") if "tp" in names else None
    sharded = tp is not None and placements[tp] == Shard(0)
    local_heads = heads // mesh.size(tp) if sharded else heads
    offset = mesh.get_local_rank(tp) * local_heads if sharded else 0
    if maximum.numel() == heads:
        return maximum, offset
    if not sharded or maximum.numel() != local_heads:
        raise ValueError("Partial QK maxima require contiguous projection-head TP shards")
    placed = maximum.new_full((heads,), float("-inf"))
    placed[offset:offset + local_heads] = maximum
    return placed, offset


def _scale_head_rows(weight: torch.Tensor, scale: torch.Tensor, nope_dim: int, tail_scale: torch.Tensor,
                     tail_dim: int, head_offset: int) -> None:
    """Scale each head's ``nope_dim`` rows by ``sqrt(scale)`` and its next ``tail_dim`` rows by ``tail_scale``.

    As in MindFormers, only the FP32 main copy is scaled when there is one; the optimizer then
    copies it back into the parameter.
    """
    factors = torch.cat((scale.sqrt()[:, None].expand(-1, nope_dim), tail_scale[:, None].expand(-1, tail_dim)),
                        dim=-1).reshape(-1, 1)
    tensor = getattr(weight, "main_param", None)
    tensor = weight if tensor is None else tensor
    if isinstance(tensor, DTensor):
        # A row factor is shared across every column shard of the projection.
        placements = tuple(Replicate() if isinstance(p, Shard) and p.dim % tensor.ndim == 1 else p
                           for p in tensor.placements)
        local = distribute_tensor(factors.to(tensor.dtype), tensor.device_mesh, placements).to_local()
        tensor.to_local().mul_(local)
    else:
        if tensor.shape[0] != factors.shape[0]:
            factors = factors.narrow(0, head_offset * (nope_dim + tail_dim), tensor.shape[0])
        tensor.mul_(factors.to(tensor.dtype))
