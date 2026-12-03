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
"""Prepare the shared Engram asset format from a Xing4 architecture JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hyper_parallel.models.deepseek_v41.configuration import build_scaled_engram_buckets
from hyper_parallel.models.deepseek_v41.tools.prepare_deepseek_v41_assets import _build_hash_multipliers
from hyper_parallel.models.xing4.configuration import ENGRAM_ARCH_FIELDS


def prepare_engram_assets(
    config_path: Path, output_path: Path, *, max_ngram_size: int | None = None,
    table_pad_multiple: int = 16, token_map_path: Path | None = None,
) -> None:
    """Generate Xing4 Engram assets for the common device Engram module.

    Args:
        config_path: Xing4 architecture JSON with the Engram field definitions.
        output_path: Destination for the prepared JSON.
        max_ngram_size: Optional correction of the largest n-gram in the source JSON.
        table_pad_multiple: Physical table row alignment, including the planned EP degree.
        token_map_path: Optional JSON array of original-to-compressed token IDs.
    """
    source = json.loads(config_path.read_bytes())
    if not isinstance(source, dict):
        raise ValueError("Xing4 architecture JSON must be an object")
    missing = set(ENGRAM_ARCH_FIELDS) - source.keys()
    if missing:
        raise ValueError(f"Missing Xing4 Engram fields: {', '.join(sorted(missing))}")
    vocab_size = source.get("vocab_size")
    compressed_size = source["engram_compressed_vocab_size"]
    if type(vocab_size) is not int or type(compressed_size) is not int or not 0 < compressed_size <= vocab_size:
        raise ValueError("Engram requires positive compressed and Xing4 vocabulary sizes")
    if token_map_path is None:
        if compressed_size != vocab_size:
            raise ValueError("Compressed Xing4 Engram requires --token-map")
        token_map = list(range(vocab_size))
    else:
        token_map = json.loads(token_map_path.read_bytes())
        if (not isinstance(token_map, list) or len(token_map) != vocab_size
                or any(type(token) is not int or not 0 <= token < compressed_size for token in token_map)
                or len(set(token_map)) != compressed_size):
            raise ValueError("Token map must cover the declared Xing4 and compressed vocabularies")
    if type(table_pad_multiple) is not int or table_pad_multiple < 1:
        raise ValueError("Engram table padding multiple must be positive")

    layers = source["engram_layer_ids"]
    order = source["engram_max_ngram_size"] if max_ngram_size is None else max_ngram_size
    if (not isinstance(layers, list) or not layers or any(type(layer) is not int or layer < 0 for layer in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError("engram_layer_ids must contain distinct nonnegative source layers")
    if type(order) is not int or order < 2:
        raise ValueError("engram_max_ngram_size must be an integer maximum order >= 2")
    heads = source["engram_n_heads"]
    base = source["engram_vocab_size"]
    primes, rows = build_scaled_engram_buckets(layers, bucket_base=base, max_ngram_size=order, num_heads=heads)
    if rows != source["engram_num_embeddings"]:
        raise ValueError(
            f"engram_max_ngram_size={order} produces {rows} rows, expected {source['engram_num_embeddings']}"
        )
    assets = {
        "source_model_type": "xing4_0", "layer_ids": layers, "max_ngram_size": order,
        "bucket_base": base, "num_heads": heads, "head_dim": source["engram_head_dim"],
        "pad_token_id": source["engram_pad_token_id"], "compressed_vocab_size": compressed_size,
        "token_map": token_map, "multipliers": _build_hash_multipliers(layers, order, compressed_size),
        "primes": primes, "num_embeddings": rows, "table_pad_multiple": table_pad_multiple,
        "padded_num_embeddings": [
            (size + table_pad_multiple - 1) // table_pad_multiple * table_pad_multiple for size in rows
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(assets) + "\n", encoding="utf-8")


def main() -> None:
    """Generate Engram assets before launching Xing4 training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-ngram-size", type=int)
    parser.add_argument("--table-pad-multiple", type=int, default=16)
    parser.add_argument("--token-map", type=Path)
    args = parser.parse_args()
    prepare_engram_assets(
        args.config, args.output, max_ngram_size=args.max_ngram_size,
        table_pad_multiple=args.table_pad_multiple, token_map_path=args.token_map,
    )


if __name__ == "__main__":
    main()
