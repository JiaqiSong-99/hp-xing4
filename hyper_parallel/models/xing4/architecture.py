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
"""Validated layer profiles and mutually exclusive Xing4 residual policies."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
import hashlib
import json
from typing import Any

from torch import nn


_ATTENTION_BUILDERS: dict[str, Callable[..., nn.Module]] = {}


def register_attention(name: str, builder: Callable[..., nn.Module]) -> None:
    """Register a model-owned constructor before calling ``create_config``.

    Constructors receive ``config``, ``layer_idx``, ``source`` and ``options``.
    Their forward accepts hidden_states and training position metadata and
    returns a Tensor or a tuple whose first entry is the attention output.
    """
    if not isinstance(name, str) or not name or not callable(builder):
        raise ValueError("Attention registration requires a name and callable builder")
    if name in _ATTENTION_BUILDERS:
        raise ValueError(f"Attention type {name!r} is already registered")
    _ATTENTION_BUILDERS[name] = builder


def _residual_mode(values: dict[str, Any], mode_key: str, legacy_key: str, default: str) -> str:
    mode = values.get(mode_key)
    legacy = values.get(legacy_key)
    if mode is None:
        mode = default if legacy is None else ("mhc" if legacy else "plain")
    if mode not in ("plain", "mhc", "attn_res"):
        raise ValueError(f"{mode_key} must be plain, mhc or attn_res; got {mode!r}")
    if legacy is not None and bool(legacy) != (mode == "mhc"):
        raise ValueError(f"{mode_key}={mode!r} conflicts with {legacy_key}={legacy!r}")
    values[mode_key], values[legacy_key] = mode, mode == "mhc"
    return mode


def _resolve_layers(values: dict[str, Any], field: str, count: int) -> list[dict[str, Any]]:
    entries = values.get(field)
    if entries is None:
        entries = ["mla"] * count
    if not isinstance(entries, (list, tuple)) or len(entries) != count:
        raise ValueError(f"{field} must contain exactly {count} entries")
    profiles = values.get("attention_profiles", {})
    if not isinstance(profiles, dict):
        raise ValueError("attention_profiles must be a mapping")
    result = []
    for index, entry in enumerate(entries):
        profile = profiles.get(entry, {"type": entry}) if isinstance(entry, str) else entry
        kind = profile.get("type") if isinstance(profile, dict) else None
        if not isinstance(kind, str) or kind not in _ATTENTION_BUILDERS:
            raise ValueError(f"Unknown attention profile at {field}[{index}]: {entry!r}")
        result.append(deepcopy(profile))
    return result


def normalize_architecture(values: dict[str, Any]) -> None:
    """Resolve legacy flags and full backbone/MTP layer lists in place."""
    mode = _residual_mode(values, "residual_mode", "enable_hyper_connections", "mhc")
    # AttnRes MTP starts with its own residual state only when explicitly requested.
    mtp_default = "plain" if mode == "attn_res" else mode
    mtp_mode = _residual_mode(values, "mtp_residual_mode", "mtp_enable_hyper_connections", mtp_default)
    if mtp_mode == "mhc" and mode != "mhc":
        raise ValueError("mtp_enable_hyper_connections requires enable_hyper_connections to be enabled")
    values["layer_attention_types"] = _resolve_layers(
        values, "layer_attention_types", values.get("num_hidden_layers", 40))
    values["mtp_attention_types"] = _resolve_layers(
        values, "mtp_attention_types", values.get("num_nextn_predict_layers", 1))
    block_size = values.setdefault("attn_res_block_size", 4)
    if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size <= 0:
        raise ValueError("attn_res_block_size must be a positive integer")
    if not isinstance(values.setdefault("attn_res_recompute", False), bool):
        raise ValueError("attn_res_recompute must be a boolean")
    if (mode == "attn_res" or mtp_mode == "attn_res") and not isinstance(
            values.setdefault("fp32_residual_connection", False), bool):
        raise ValueError("fp32_residual_connection must be a boolean")
    if values.setdefault("attn_res_backend", "eager") not in ("eager", "ascendc"):
        raise ValueError("attn_res_backend must be eager or ascendc")


def attention_profile(config: Any, layer_idx: int) -> dict[str, Any]:
    """Return the resolved profile for a backbone layer or an MTP depth."""
    if layer_idx < config.num_hidden_layers:
        return config.layer_attention_types[layer_idx]
    return config.mtp_attention_types[layer_idx - config.num_hidden_layers]


def build_attention(config: Any, layer_idx: int, source: nn.Module) -> nn.Module:
    """Construct all native attention parameters before distributed rewrites."""
    options = dict(attention_profile(config, layer_idx))
    kind = options.pop("type")
    module = _ATTENTION_BUILDERS[kind](config=config, layer_idx=layer_idx, source=source, options=options)
    module.attention_type = kind
    return module


def architecture_fingerprint(config: Any) -> bytes | None:
    """Identify training semantics independently of eager/fused execution choice.

    Legacy MLA with plain/mHC retains the original checkpoint schema. New
    architectures require this identity, including block schedule and MTP modes.
    """
    profiles = config.layer_attention_types + config.mtp_attention_types
    use_nope = getattr(config, "mla_use_nope", False)
    if (all(profile["type"] == "mla" for profile in profiles)
            and not use_nope
            and config.residual_mode != "attn_res" and config.mtp_residual_mode != "attn_res"):
        return None
    payload = {
        "version": 1,
        "layers": [{key: value for key, value in item.items() if key != "backend"} for item in profiles],
        "num_hidden_layers": config.num_hidden_layers,
        "residual_mode": config.residual_mode,
        "mtp_residual_mode": config.mtp_residual_mode,
        "attn_res_block_size": config.attn_res_block_size,
        "optimizer_policy": "conv_and_residual_queries_adamw_v1",
    }
    if use_nope:
        payload["mla_use_nope"] = True
    if ((config.residual_mode == "attn_res" or config.mtp_residual_mode == "attn_res")
            and getattr(config, "fp32_residual_connection", False)):
        payload["attn_res_precision"] = "fp32_residual_v1"
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).digest()
