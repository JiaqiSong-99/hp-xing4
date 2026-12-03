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
"""Model-owned depth attention; history belongs to one forward invocation."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from hyper_parallel.components.functional.attention_residuals import block_attention_residuals


class Xing4AttentionResidual(nn.Module):
    """Learn a pseudo-query and RMS scale over complete residual blocks."""

    def __init__(self, hidden_size: int, eps: float, backend: str, initializer_range: float,
                 recompute: bool = False) -> None:
        """Create FP32 parameters, including under meta-device construction."""
        super().__init__()
        self.projection = nn.Parameter(torch.empty(1, hidden_size, dtype=torch.float32))
        self.norm_weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.eps, self.backend = eps, backend
        self.initializer_range = initializer_range
        self.recompute = recompute
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Match the reference normal pseudo-query and unit RMS scale."""
        if not getattr(self.projection, "_is_hf_initialized", False):
            nn.init.normal_(self.projection, std=self.initializer_range)
        if not getattr(self.norm_weight, "_is_hf_initialized", False):
            nn.init.ones_(self.norm_weight)

    def forward(self, prefix: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        """Mix blocks, optionally rematerializing only pure depth-attention math."""
        if self.recompute and self.training and torch.is_grad_enabled():
            return checkpoint(self._mix, prefix, history, use_reentrant=False)
        return self._mix(prefix, history)

    def _mix(self, prefix: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        """Mix [B,S,H] current values with [B,S,N,H] completed blocks."""
        shape = prefix.shape
        result = block_attention_residuals(
            prefix.reshape(-1, shape[-1]), history.reshape(shape[0] * shape[1], history.shape[2], shape[-1]),
            self.projection, self.norm_weight, norm_eps=self.eps, backend=self.backend,
        )
        return result.reshape(shape)
