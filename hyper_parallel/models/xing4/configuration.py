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
"""Load the Xing4 model JSON and resolve its training architecture."""

from collections.abc import Mapping, Sequence
from inspect import signature
import json
from pathlib import Path
from typing import Any

from hyper_parallel.models.xing4.transformer.configuration_xing4_0 import Xing4_0Config


_ATTENTION_NAMES = {"linear_attention": "kda", "deepseek_sparse_attention": "dsa"}
_INACTIVE_OPTIONS = {
    "cmhc_enable": False,
    "index_kpool": 0,
    "index_kpool_always_select_tail": False,
    "index_kpool_compress": False,
}
_FIXED_OPTIONS = {"moe_layer_freq": 1, "topk_method": "noaux_tc", "scoring_func": "sigmoid"}
_INDEXER_FIELDS = {
    "index_head_dim": "index_head_dim",
    "index_n_heads": "index_n_heads",
    "index_topk": "index_topk",
    "indexer_rope_interleave": "index_rope_interleaved",
}
_EXCLUDED_METADATA = {"cmhc_gamma", "cmhc_gamma_num_layers"}
ENGRAM_ARCH_FIELDS = (
    "engram_layer_ids", "engram_num_embeddings", "engram_max_ngram_size",
    "engram_vocab_size", "engram_n_heads", "engram_head_dim",
    "engram_pad_token_id", "engram_compressed_vocab_size",
)
ENGRAM_HOST_BUDGET_DEFAULTS = {
    "engram_max_pending_entries": 1_000_000,
    "engram_max_sparse_rows_per_step": 1_000_000,
}
_JSON_FIELDS = (
    (set(signature(Xing4_0Config.__init__).parameters) - {"self", "kwargs"})
    | _INACTIVE_OPTIONS.keys() | _INDEXER_FIELDS.keys() | _EXCLUDED_METADATA | set(ENGRAM_ARCH_FIELDS)
    | ENGRAM_HOST_BUDGET_DEFAULTS.keys()
    | {"engram_assets_path", "engram_storage_backend", "engram_sparse_adam_config",
       "architectures", "model_type", "torch_dtype", "transformers_version", "auto_map",
       "attn_res_enable", "attn_res_block_size", "layer_types", "linear_attn_config",
       "num_residual_streams", "rope_parameters", "mla_use_nope", "index_share_for_mtp_iteration"}
)


def _map_mixed_attention(values: dict[str, Any]) -> None:
    """Map the released layer table and build the KDA and DSA profiles."""
    layer_types = values.pop("layer_types", None)
    linear = values.pop("linear_attn_config", None)
    if layer_types is None and linear is None and not (_INDEXER_FIELDS.keys() & values.keys()):
        return
    if not isinstance(layer_types, list) or not isinstance(linear, dict):
        raise ValueError("Mixed Xing4 JSON requires both layer_types and linear_attn_config")
    required = {"num_heads", "gate_lower_bound", "head_dim", "short_conv_kernel_size", "kda_layers", "full_attn_layers"}
    if linear.keys() != required:
        raise ValueError("Unexpected or missing linear_attn_config fields: "
                         + ", ".join(sorted(linear.keys() ^ required)))
    if len(layer_types) != values.get("num_hidden_layers") or any(
            name not in _ATTENTION_NAMES for name in layer_types):
        raise ValueError("layer_types must declare KDA or DSA for each Xing4 decoder layer")
    kda_ids = [index for index, name in enumerate(layer_types) if name == "linear_attention"]
    dsa_ids = [index for index, name in enumerate(layer_types) if name == "deepseek_sparse_attention"]
    if linear["kda_layers"] != kda_ids or linear["full_attn_layers"] != dsa_ids:
        raise ValueError("linear_attn_config layer lists must match layer_types")
    values["layer_attention_types"] = [_ATTENTION_NAMES[name] for name in layer_types]
    mapped = {
        "kda": {"type": "kda", "num_heads": linear["num_heads"], "gate_lower_bound": linear["gate_lower_bound"],
                "head_k_dim": linear["head_dim"], "head_v_dim": linear["head_dim"],
                "conv_kernel_size": linear["short_conv_kernel_size"]},
        "dsa": {"type": "dsa", **{target: values.pop(source) for source, target in _INDEXER_FIELDS.items()}},
    }
    profiles = values.get("attention_profiles", {})
    values["attention_profiles"] = {
        **profiles, **{name: {**options, **profiles.get(name, {})} for name, options in mapped.items()},
    }


def load_xing4_config(
    config_path: str,
    overrides: Mapping[str, Any] | None = None,
    layer_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Read a local Xing4 JSON and apply training overrides.

    Args:
        config_path: Local JSON file or directory containing config.json.
        overrides: Recipe fields applied after the JSON is read.
        layer_indices: Ordered source-layer indices for a validation crop.

    Returns:
        Model fields accepted by the Xing4 training builder.

    Raises:
        ValueError: The source requests an unsupported feature or an invalid crop.
    """
    path = Path(config_path).expanduser()
    if path.is_dir():
        path = path / "config.json"
    source = json.loads(path.read_bytes())
    if not isinstance(source, dict) or source.get("model_type") not in (Xing4_0Config.model_type, "place_holder"):
        raise ValueError(f"{path} must contain a Xing4 model config")
    unknown = source.keys() - _JSON_FIELDS
    if unknown:
        raise ValueError(f"Unmapped Xing4 JSON fields: {', '.join(sorted(unknown))}")

    values = {**source, **(overrides or {})}
    unsupported = [f"{name} (training requires {expected!r})"
                   for name, expected in {**_INACTIVE_OPTIONS, **_FIXED_OPTIONS}.items()
                   if values.get(name, expected) != expected]
    if unsupported:
        raise ValueError("Set explicit model.config overrides for unsupported Xing4 options: "
                         + ", ".join(unsupported))
    for name in _EXCLUDED_METADATA | _INACTIVE_OPTIONS.keys() | {"model_type"}:
        values.pop(name, None)
    if values.get("engram_layer_ids") == []:
        for name in ENGRAM_ARCH_FIELDS:
            values.pop(name, None)
    streams = values.get("num_residual_streams")
    if streams is not None and values.get("hc_mult", streams) != streams:
        raise ValueError("num_residual_streams must agree with hc_mult")
    if "attn_res_enable" in values:
        attn_res = values.pop("attn_res_enable")
        if attn_res:
            values.setdefault("residual_mode", "attn_res")
        if attn_res != (values.get("residual_mode") == "attn_res"):
            raise ValueError("attn_res_enable must agree with residual_mode")
    if "torch_dtype" in values:
        dtype = values.pop("torch_dtype")
        values.setdefault("params_dtype", dtype)
        values.setdefault("compute_dtype", dtype)
    rope = values.pop("rope_scaling", None)
    if rope:
        rope = dict(rope)
        rope["rope_type"] = rope.pop("type", rope.get("rope_type", "default"))
        rope.setdefault("rope_theta", values.get("rope_theta", 10000.0))
        values.setdefault("rope_parameters", rope)
    _map_mixed_attention(values)
    if layer_indices is not None:
        depth = values["num_hidden_layers"]
        if not layer_indices or any(type(index) is not int or not 0 <= index < depth for index in layer_indices):
            raise ValueError(f"layer_indices must contain source layer indices in [0, {depth})")
        if list(layer_indices) != sorted(set(layer_indices)):
            raise ValueError("layer_indices must be unique and in source order")
        if values.get("engram_assets_path"):
            values["engram_source_depth"] = depth
            values["engram_source_layers"] = list(layer_indices)
        layer_types = values.get("layer_attention_types", ["mla"] * depth)
        values["layer_attention_types"] = [layer_types[index] for index in layer_indices]
        values["num_hidden_layers"] = len(layer_indices)
        values["first_k_dense_replace"] = sum(index < values.get("first_k_dense_replace", 2)
                                              for index in layer_indices)
    return values


def load_engram_assets(config: Xing4_0Config) -> dict[str, Any] | None:
    """Read prepared Engram metadata and validate it against the Xing4 backbone."""
    path = getattr(config, "engram_assets_path", None)
    if not path:
        if getattr(config, "engram_layer_ids", None) or getattr(config, "engram_config_path", None):
            raise ValueError("Prepare Xing4 Engram assets and set engram_assets_path in the model config")
        return None
    assets = json.loads(Path(path).expanduser().read_bytes())
    if not isinstance(assets, dict) or assets.get("source_model_type", "xing4_0") != "xing4_0":
        raise ValueError("Engram assets must describe a Xing4 model")
    required = {"layer_ids", "token_map", "max_ngram_size", "num_heads", "head_dim", "pad_token_id",
                "num_embeddings", "primes", "multipliers"}
    missing = required - assets.keys()
    if missing:
        raise ValueError(f"Missing Xing4 Engram asset fields: {', '.join(sorted(missing))}")
    layers = assets["layer_ids"]
    depth = getattr(config, "engram_source_depth", config.num_hidden_layers)
    if (not isinstance(layers, list) or not layers
            or any(type(layer) is not int or not 0 <= layer < depth for layer in layers)
            or len(layers) != len(set(layers))):
        raise ValueError("Engram assets must identify distinct Xing4 source layers")
    mapping = assets["token_map"]
    pad_id = assets["pad_token_id"]
    if (not isinstance(mapping, list) or len(mapping) != config.vocab_size
            or any(type(token) is not int or token < 0 for token in mapping)
            or type(pad_id) is not int or not 0 <= pad_id < config.vocab_size):
        raise ValueError("Engram assets must map every Xing4 vocabulary ID and have a valid padding ID")
    compressed_tokens = set(mapping)
    if (not compressed_tokens or min(compressed_tokens) != 0
            or max(compressed_tokens) != len(compressed_tokens) - 1
            or assets.get("compressed_vocab_size", len(compressed_tokens)) != len(compressed_tokens)):
        raise ValueError("Engram token_map must cover the declared compressed vocabulary")
    for name, minimum in (("max_ngram_size", 2), ("num_heads", 1), ("head_dim", 1)):
        if type(assets[name]) is not int or assets[name] < minimum:
            raise ValueError(f"Engram asset {name} must be an integer >= {minimum}")
    logical = assets["num_embeddings"]
    padded = assets.setdefault("padded_num_embeddings", logical)
    primes = assets["primes"]
    if any(len(rows) != len(layers) for rows in (logical, padded, primes, assets["multipliers"])):
        raise ValueError("Engram assets must provide one hash layout and table size per layer")
    for layer, size, storage, buckets in zip(layers, logical, padded, primes, strict=True):
        if type(size) is not int or type(storage) is not int or not 0 < size <= storage:
            raise ValueError(f"Invalid Engram table sizes on Xing4 layer {layer}")
        if size != sum(sum(heads) for heads in buckets):
            raise ValueError(f"Engram table size does not match the hash buckets on Xing4 layer {layer}")
    return assets
