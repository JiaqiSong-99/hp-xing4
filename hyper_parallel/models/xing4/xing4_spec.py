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
"""Module replacement, sharding and recomputation policies for Xing4."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hyper_parallel.components.modules import Engram, GroupedExperts
from hyper_parallel.components.modules.attention.deepseek_sparse_attention import DeepseekSparseAttentionModule
from hyper_parallel.components.modules.engram import EngramModule
from hyper_parallel.components.modules.engram.host_engram_table import HostEngramTable
from hyper_parallel.components.modules.engram.host_state import HostEngramState, build_host_engram_state
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsModule
from hyper_parallel.data.batching.runtime_input import RuntimeInputAdapter
from hyper_parallel.distributed.tensor_parallel.param_role import ParamRole
from hyper_parallel.models.adapter_spec import ModelAdapterSpec, RecomputePolicy
from hyper_parallel.models.external_state import ExternalBuildContext
from hyper_parallel.models.registry import register_custom_model
from hyper_parallel.models.replacement import ModuleReplacementRequest
from hyper_parallel.models.xing4.components.deepseek_sparse_attention import build_deepseek_sparse_attention
from hyper_parallel.models.xing4.components.multi_latent_attention import (
    Xing4MultiLatentAttention, build_multi_latent_attention,
)
from hyper_parallel.models.xing4.dataset_adapter import Xing4EngramRuntime


def _text_batch_runtime(config: Any, runtime: RuntimeInputAdapter | None) -> RuntimeInputAdapter | None:
    """Add document boundaries when the model enables Engram through its assets."""
    if getattr(config, "engram_assets_path", None):
        return Xing4EngramRuntime(runtime)
    return runtime


def _replacements(model: Any, context: Mapping[str, Any]) -> tuple[ModuleReplacementRequest, ...]:
    """Select public attention families with the source model semantics."""
    del context
    attention = [(name, layer) for name, layer in model.named_modules() if name.endswith(".self_attn")]
    sparse = tuple(name for name, layer in attention if layer.__class__ is DeepseekSparseAttentionModule)
    requests = [ModuleReplacementRequest(match=sparse, target=build_deepseek_sparse_attention)] if sparse else []
    multi_latent = tuple(name for name, layer in attention if isinstance(layer, Xing4MultiLatentAttention))
    if multi_latent:
        requests.append(ModuleReplacementRequest(
            match=multi_latent, target=build_multi_latent_attention,
        ))
    if any(isinstance(module, EngramModule) for module in model.modules()):
        backend = getattr(model.config, "engram_storage_backend", "device")
        requests.append(ModuleReplacementRequest(
            match=("model.layers.*.engram",), target=Engram, module_type=EngramModule,
            kwargs={"engram_storage_backend": "host"} if backend == "host" else {},
        ))
    if any(isinstance(module, GroupedExpertsModule) for module in model.modules()):
        # Recipe replacements take precedence. Keep a default for unmatched MTP experts.
        requests.append(ModuleReplacementRequest(
            match=("*.mlp.experts",), target=GroupedExperts, module_type=GroupedExpertsModule,
        ))
    return tuple(requests)


def build_recompute_policy() -> RecomputePolicy:
    """Expose whole decoder and MTP blocks; layer selection remains a recipe choice."""
    return RecomputePolicy(region_patterns=("model.layers.*", "mtp.layers.*"))


def _external_state(model: Any, context: ExternalBuildContext) -> HostEngramState | None:
    """Pass the Xing4 asset and initialization policy to the shared Host component."""
    config = model.config
    if (getattr(config, "engram_storage_backend", "device") == "host"
            and getattr(context.mesh_context, "pp_size", 1) > 1):
        raise ValueError("Xing4 Host Engram currently requires pp_size=1")
    state = build_host_engram_state(
        model, context, assets_path=getattr(config, "engram_assets_path", None),
        initializer_std=getattr(config, "initializer_range", None), match_projection_dtype=True,
    )
    if state is not None and (not state.tables or any(not param.requires_grad for param in state.parameters.values())):
        raise ValueError("Xing4 Host Engram requires at least one table and every selected table must be trainable")
    return state


def get_fsdp_excluded_subtrees(model: Any) -> tuple[str, ...]:
    """Use the declared MTP depths instead of inferring nested decoder units."""
    return () if model.mtp is None else ("mtp",)


def get_fsdp_wrap_modules(model: Any) -> tuple[str, ...]:
    """Wrap each MTP depth and separate EP-owned Engram tables from dense projections."""
    mtp_units = (() if model.mtp is None else
                 tuple(f"mtp.layers.{name}" for name, _ in model.mtp.layers.named_children()))
    engram_units = tuple(
        fqn for fqn, module in model.named_modules()
        if fqn.endswith((".engram.embed", ".engram.wkv")) and not isinstance(module, HostEngramTable)
    )
    return engram_units + mtp_units


def get_fsdp_execution_order(model: Any, module_fqns: tuple[str, ...]) -> tuple[str, ...]:
    """Place Engram children next to the backbone layer that executes them."""
    del model
    selected = set(module_fqns)
    child_suffixes = ("engram.embed", "engram.wkv", "mlp.experts", "mtp_block.mlp.experts")
    child_units = {
        f"{parent}.{suffix}"
        for parent in module_fqns for suffix in child_suffixes
    } & selected
    order = []
    for fqn in module_fqns:
        if fqn in child_units:
            continue
        order.append(fqn)
        for suffix in child_suffixes:
            child = f"{fqn}.{suffix}"
            if child in selected:
                order.append(child)
    order.extend(fqn for fqn in module_fqns if fqn not in order)
    return tuple(order)


def build_parameter_sharding_rules() -> list[tuple[list[str], Any]]:
    """Declare model-owned projection and convolution roles before generic rules.

    The mHC, stream-collapse head and MTP fusion parameters are declared
    replicated by the recipe's ``plan_overrides``.

    Returns:
        Name patterns and their parameter roles.
    """
    return [
        (["linear_qkv", "engram"], ParamRole.REPLICATED),
        (["q_b_proj", "kv_b_proj"], ParamRole.COLWISE),
        ([".self_attn.q_conv1d.", ".self_attn.k_conv1d.", ".self_attn.v_conv1d.",
          ".self_attn.f_a_proj.", ".self_attn.f_b_proj.", ".self_attn.b_proj.",
          ".self_attn.g_proj.", ".self_attn.indexer.", ".self_attn.a_log",
          ".self_attn.dt_bias"], ParamRole.REPLICATED),
    ]


register_custom_model(
    "Xing4ForCausalLM",
    "hyper_parallel.models.xing4.modeling_xing4",
    "Xing4ForCausalLM",
)

MODEL_SPEC = ModelAdapterSpec(
    architecture="Xing4ForCausalLM",
    model_type="xing4_0",
    replacements=_replacements,
    recompute=build_recompute_policy,
    sharding_rules=build_parameter_sharding_rules,
    fsdp_wrap_modules=get_fsdp_wrap_modules,
    fsdp_execution_order=get_fsdp_execution_order,
    fsdp_excluded_subtrees=get_fsdp_excluded_subtrees,
    external_state=_external_state,
    text_batch_runtime=_text_batch_runtime,
)

__all__ = ["MODEL_SPEC"]
