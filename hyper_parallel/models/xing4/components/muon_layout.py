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
"""Logical MLA/MLP matrix boundaries for framework Muon callbacks."""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import cached_property
from typing import Any

import torch  # pylint: disable=forbidden-backend-import

from hyper_parallel.core.optimizer.muon import NSInputTransform


@dataclass(frozen=True)
class Xing4MuonLayout:
    """Describe complete logical matrices for the Muon callbacks.

    Tensor-parallel fragments must contain complete matrix axes; independent
    expert batches may stay local. The framework scales each logical matrix.
    ``base_layout`` determines logical matrices; ``headwise`` independently
    subdivides each Q/KV logical matrix by head.
    """

    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    num_attention_heads: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    n_shared_experts: int = 0
    base_layout: str = "mindformers_pynative"
    headwise: bool = False

    def __post_init__(self) -> None:
        """Validate the independent base-layout and head-wise options."""
        if self.base_layout not in ("native", "mindformers_pynative"):
            raise ValueError(f"Unknown Xing4 Muon layout: {self.base_layout!r}")
        if not isinstance(self.headwise, bool):
            raise ValueError("Xing4 Muon headwise must be a bool")

    @classmethod
    def from_config(cls, config: Any, *, base_layout: str = "mindformers_pynative",
                    headwise: bool = False) -> "Xing4MuonLayout":
        """Read logical-matrix dimensions from a model configuration.

        Args:
            config: Configuration containing MLA and expert dimensions.
            base_layout: Whole-matrix or MindFormers logical-matrix grouping.
            headwise: Whether each Q/KV logical matrix is subdivided by head.

        Returns:
            The logical matrix layout.
        """
        dimensions = {item.name: getattr(config, item.name) for item in fields(cls)
                      if item.name not in ("base_layout", "headwise") and hasattr(config, item.name)}
        return cls(**dimensions, base_layout=base_layout, headwise=headwise)

    @staticmethod
    def _check_shape(name: str, tensor: torch.Tensor, shape: tuple[int, ...]) -> None:
        """Require a complete logical matrix, including its non-split axis."""
        if tuple(tensor.shape) != shape:
            raise ValueError(f"Unexpected Xing4 Muon shape for {name}: {tuple(tensor.shape)}; expected {shape}")

    @cached_property
    def _row_sections(self) -> dict[str, tuple[int, ...]]:
        """Map parameter suffixes to contiguous logical row sizes."""
        shared_rows = self.n_shared_experts * self.moe_intermediate_size
        return {
            "self_attn.linear_qkv.weight": (self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim),
            "mlp.linear_fc1.weight": (self.intermediate_size, self.intermediate_size),
            "shared_experts.linear_fc1.weight": (shared_rows, shared_rows),
        }

    def _head_views(self, tensor: torch.Tensor) -> list[torch.Tensor]:
        """Split a validated complete group into 2D views, including one-row heads."""
        return list(tensor.view(self.num_attention_heads, -1, tensor.shape[-1]).unbind(0))

    def reshape_fn(self, name: str, tensor: torch.Tensor) -> list[torch.Tensor]:
        """Expose head, fused-row or expert-channel groups as storage-sharing views.

        Heads stay 2D so a one-row head cannot be interpreted as a Conv3D matrix.

        Args:
            name: Full model parameter name.
            tensor: Complete logical gradient or local expert batch.

        Returns:
            Matrix views for independent Muon updates.
        """
        if self.base_layout == "native":
            return self._native_views(name, tensor)
        if name.endswith(".mlp.experts.gate_up_proj"):
            self._check_shape(name, tensor, (tensor.shape[0], 2 * self.moe_intermediate_size, self.hidden_size))
            return list(tensor.split(self.moe_intermediate_size, dim=-2))
        rows = self._row_sections.get(".".join(name.split(".")[-3:]))
        if rows is None:
            return [tensor]
        self._check_shape(name, tensor, (sum(rows), self.hidden_size))
        return list(tensor.split(rows, dim=0))

    def _native_views(self, name: str, tensor: torch.Tensor) -> list[torch.Tensor]:
        """Retain whole matrices, optionally exposing independent Q/KV heads."""
        if not self.headwise:
            return [tensor]
        if name.endswith(".self_attn.q_b_proj.weight"):
            width = self.qk_nope_head_dim + self.qk_rope_head_dim
            self._check_shape(name, tensor, (self.num_attention_heads * width, self.q_lora_rank))
        elif name.endswith(".self_attn.kv_b_proj.weight"):
            width = self.qk_nope_head_dim + self.v_head_dim
            self._check_shape(name, tensor, (self.num_attention_heads * width, self.kv_lora_rank))
        else:
            return [tensor]
        return self._head_views(tensor)

    def ns_transform_fn(self, name: str, tensor: torch.Tensor) -> NSInputTransform | None:
        """Gather channels across heads and restore native rows after NS.

        The MindFormers layout splits Q no-RoPE/RoPE and KV key/value before
        optional head subdivision. The native layout uses reshape_fn directly.

        Args:
            name: Full model parameter name.
            tensor: Complete MLA projection gradient.

        Returns:
            Matrix groups and their inverse mapping, or None for other weights.
        """
        if self.base_layout == "native":
            return None
        if name.endswith(".self_attn.q_b_proj.weight"):
            first, second, columns = self.qk_nope_head_dim, self.qk_rope_head_dim, self.q_lora_rank
        elif name.endswith(".self_attn.kv_b_proj.weight"):
            first, second, columns = self.qk_nope_head_dim, self.v_head_dim, self.kv_lora_rank
        else:
            return None
        heads = self.num_attention_heads
        width = first + second
        self._check_shape(name, tensor, (heads * width, columns))
        grouped = tensor.view(heads, width, columns)
        pieces = [grouped[:, :first].contiguous().view(heads * first, columns),
                  grouped[:, first:].contiguous().view(heads * second, columns)]
        if self.headwise:
            pieces = [head for piece in pieces for head in self._head_views(piece)]

        def restore(updates: list[torch.Tensor], output: torch.Tensor) -> None:
            """Scatter group updates without changing their per-matrix scale.

            Args:
                updates: Independent NS updates for the prepared matrix groups.
                output: Destination in the model's original interleaved row order.
            """
            destination = output.view(heads, width, columns)
            if self.headwise:
                updates = [torch.cat(updates[:heads], dim=0), torch.cat(updates[heads:], dim=0)]
            destination[:, :first].copy_(updates[0].view(heads, first, columns))
            destination[:, first:].copy_(updates[1].view(heads, second, columns))

        return NSInputTransform(tensors=pieces, restore=restore)
