# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRv2 state for Higgs Audio V2 request binding and cleanup."""

from __future__ import annotations

from typing import Any

import torch
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.states import RequestState

from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState

__all__ = ["HiggsAudioV2ModelState"]


class HiggsAudioV2ModelState(OmniModelState):
    """Keep model-owned audio history aligned with MRv2 request rows."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.audio_buffer = None
        if model.mrv2_forward_returns_tensor:
            self.audio_buffer = torch.zeros(
                (vllm_config.scheduler_config.max_num_seqs, model.config.hidden_size),
                dtype=self.dtype,
                device=device,
            )

    def can_replay_decode(self, batch) -> bool:
        # New, resumed and mixed batches must run the normal embedding
        # and DualFFN routing path until every row owns a feedback frame.
        if self.audio_buffer is None or batch.has_prefill:
            return False
        history = getattr(self.model, "_audio_state", {})
        return all(history.get(str(rid), {}).get("audio_out_ids") is not None for rid in batch.req_ids)

    def prepare_dummy_inputs(self, num_reqs, num_tokens):
        values = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if self.audio_buffer is not None and num_tokens == num_reqs:
            values["audio_decode_embeds"] = self.audio_buffer[:num_tokens]
        return values

    def stage_decode_feedback(self, input_batch):
        n = input_batch.num_reqs
        history = self.model._audio_state
        frames = [history[str(rid)]["audio_out_ids"][:, -1] for rid in input_batch.req_ids[:n]]
        self.audio_buffer[:n].copy_(self.model.embed_audio_codes(torch.stack(frames, dim=1)))
        self.audio_buffer[n : input_batch.num_tokens_after_padding].zero_()

    def prepare_inputs(self, input_batch: InputBatch, req_states: RequestState) -> dict[str, Any]:
        inputs = super().prepare_inputs(input_batch, req_states)
        num_reqs = input_batch.num_reqs
        self.model.prepare_runner_inputs(
            req_ids=input_batch.req_ids[:num_reqs],
            query_start_loc=input_batch.query_start_loc_np[: num_reqs + 1],
            input_ids=input_batch.input_ids,
            positions=input_batch.positions,
        )
        return inputs

    def on_requests_finished(self, req_ids: set[str]) -> None:
        super().on_requests_finished(req_ids)
        self.model.on_requests_finished(req_ids)
