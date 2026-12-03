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

"""DeepSeek V4.1 parameter groups for the Xing4 Engram module."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from torch import nn

from hyper_parallel.components.modules.engram import EngramModule
from hyper_parallel.components.optim.parameter_groups import get_adamw_param_groups, split_muon_adamw_params
from hyper_parallel.core.optimizer import get_hyper_optimizer
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer


class Xing4EngramOptimizer:
    """Keep the Xing4 optimizer for the backbone and apply V4.1 groups to Engram."""

    def __init__(
        self, model: nn.Module, muon_config: dict[str, Any], adamw_config: dict[str, Any],
        no_decay_params: list[str], extra_adamw_name_keywords: Sequence[str] = (),
        excluded_param_ids: Sequence[int] = (),
    ) -> None:
        """Partition Engram and backbone weights before constructing the leaf optimizers."""
        modules = [module for module in model.modules() if isinstance(module, EngramModule)]
        excluded = set(excluded_param_ids)
        tables = [module.embed.weight for module in modules
                  if module.embed.weight.requires_grad and id(module.embed.weight) not in excluded]
        projections = [module.wkv.weight for module in modules
                       if module.wkv.weight.requires_grad and id(module.wkv.weight) not in excluded]
        scales = [param for module in modules for param in (module.q_weight, module.k_weight)
                  if param.requires_grad and id(param) not in excluded]
        excluded.update(id(param) for param in (*tables, *projections, *scales))
        muon_params, adamw_params, _, _ = split_muon_adamw_params(
            model, extra_adamw_name_keywords=extra_adamw_name_keywords, excluded_param_ids=excluded,
        )
        adamw_groups, _ = get_adamw_param_groups(
            model, weight_decay=adamw_config.get("adamw_weight_decay", 1e-2), no_decay_params=no_decay_params,
            allowed_param_ids=[id(param) for param in adamw_params],
        )
        if scales:
            adamw_groups.append({"params": scales, "weight_decay": 0.0, "betas": (0.9, 0.95), "eps": 1e-20})
        muon_groups = [{"params": muon_params}] if muon_params else []
        if projections:
            muon_groups.append({
                "params": projections, "momentum": (0.95, 0.95), "nesterov": True,
                "weight_decay": 0.1, "matched_adamw_rms": 0.18,
            })
        # LambdaLR scales each group's initial LR throughout warmup and decay.
        base_lr = next((muon_config[key] for key in reversed(muon_config) if key in ("lr", "muon_lr")), 2e-2)
        self.optimizer = get_hyper_optimizer(
            model=model, muon_params=muon_groups, adamw_params=adamw_groups,
            muon_kwargs=muon_config, adamw_kwargs=adamw_config,
            sinkhorn_params=[{"params": tables}] if tables else [],
            sinkhorn_kwargs={"lr": 5 * base_lr},
        )

    def get_optimizer(self) -> ChainedOptimizer:
        """Return the optimizer chain expected by the Trainer."""
        return self.optimizer
