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
"""Adapt framework text batches and indexed MF records for Xing4 training."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from hyper_parallel.data.batching.runtime_input import RuntimeInputAdapter, RuntimeInputContext
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.data.indexed.indexed_pretrain_dataset import GPTFromMRDataset


class Xing4EngramRuntime(RuntimeInputAdapter):
    """Add Engram's local document-start mask to the text forward inputs."""

    def __init__(self, inner: RuntimeInputAdapter | None) -> None:
        """Preserve the runtime adapter already selected by the recipe."""
        self.inner = inner

    def runtime_input_fields(self) -> tuple[str, ...]:
        """Declare the recipe's fields alongside the Engram mask."""
        fields = () if self.inner is None else self.inner.runtime_input_fields()
        return tuple(dict.fromkeys((*fields, "engram_segment_starts")))

    def prepare_graph_inputs(self, model_inputs: dict[str, Any]) -> dict[str, Any]:
        """Keep the recipe adapter's graph input preparation when configured."""
        return model_inputs if self.inner is None else self.inner.prepare_graph_inputs(model_inputs)

    def build_runtime_inputs(
            self, *, batch: Mapping[str, Any], context: RuntimeInputContext,
    ) -> Mapping[str, Any]:
        """Project flattened global document boundaries onto each CP-local row."""
        inputs = {} if self.inner is None else dict(self.inner.build_runtime_inputs(batch=batch, context=context))
        if "engram_segment_starts" in inputs:
            return inputs

        boundaries = batch["cu_seq_lens"]
        batch_size, local_length = context.local_input_shape
        global_length = local_length * context.parallel_sizes["cp"]
        local_start = local_length * context.parallel_ranks["cp"]
        row_starts = torch.arange(batch_size, device=boundaries.device, dtype=boundaries.dtype) * global_length
        columns = torch.arange(
            local_start, local_start + local_length, device=boundaries.device, dtype=boundaries.dtype,
        )
        positions = row_starts[:, None] + columns
        # A CP slice can start inside a document. Only the original boundaries reset Engram history.
        boundary_indices = torch.bucketize(positions, boundaries[1:], right=True)
        inputs["engram_segment_starts"] = positions == boundaries[boundary_indices]
        return inputs


class Xing4MFRecordDataset(GPTFromMRDataset):
    """Truncate or pad each selected document independently before label shifting.

    The parent supplies reader construction, split indices and sample count.
    Only record preparation differs from its fixed-length, unpadded contract.
    Sampling, collation and parallel batch distribution remain framework-owned.
    """

    def _finalize(self) -> None:
        """Require one extra label token and enough records in the selected split."""
        if not self.config.add_extra_token_to_sequence or self._pad_token_id < 0:
            raise ValueError("MF records require S+1 shifting and an explicit tokenizer pad ID")
        if self.num_samples > len(self.indices):
            raise ValueError(f"Requested {self.num_samples} samples from {len(self.indices)} records")
        self.indices = self.indices[:self.num_samples]

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        """Return shifted tokens and labels for one document, without packing."""
        sequence_id = int(self.indices[index])
        window = self.config.sequence_length + 1
        count = min(int(self.dataset.sequence_lengths[sequence_id]), window)
        text = np.full(window, self._pad_token_id, dtype=np.int64)
        text[:count] = self.dataset.get(sequence_id, length=count)
        if np.any(text < 0) or np.any(text >= self.config.tokenizer.vocab_size):
            raise ValueError(f"Record {sequence_id} contains a token outside the tokenizer vocabulary")
        # An EOD before the last input token also separates any following pad positions.
        if np.any(text[:-2] == self.config.tokenizer.eod):
            raise ValueError(f"Record {sequence_id} requires intra-record EOD attention, unsupported by Xing4")
        tokens, labels = text[:-1].copy(), text[1:].copy()
        # Preserve pad-ID supervision before mapping input padding to token zero.
        labels[labels == self._pad_token_id] = IGNORE_INDEX
        tokens[tokens == self._pad_token_id] = 0
        return {"input_ids": tokens, "labels": labels}
