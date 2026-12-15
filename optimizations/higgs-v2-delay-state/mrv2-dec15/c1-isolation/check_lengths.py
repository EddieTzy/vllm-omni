# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.stage_input_processors.higgs_audio_v2 import (
    talker2code2wav,
    talker2code2wav_async_chunk,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("chunk,context", [(1, 0), (4, 2), (25, 25)])
@pytest.mark.parametrize("separate_eof", [False, True])
def test_interleaved_stream_matches_offline(chunk, context, separate_eof):
    cfg = {"codec_chunk_frames": chunk, "codec_left_context_frames": context}
    tm = SimpleNamespace(
        connector=SimpleNamespace(config={"extra": cfg}),
        request_payload={},
        code_prompt_token_ids=defaultdict(list),
    )
    streams = {}
    for length in [50, 51, 56, 57, 58, 60, 62, 63, 64, 65, 66, 67, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 178, 180, 181, 182, 183, 184, 186, 193, 194, 195, 197, 202, 205, 218, 219, 233, 249]:
        pos = torch.arange(length)[:, None] - torch.arange(8)[None, :]
        rows = (pos + length + torch.arange(8) * 64).masked_fill(pos <= 0, 1024)
        if length >= 10:
            rows[pos >= length - 8] = 1025
        streams[str(length)] = rows

    actual: defaultdict[str, list[torch.Tensor]] = defaultdict(list)
    for t in range(250):
        for key, rows in streams.items():
            last = len(rows) - 1 + int(separate_eof)
            if t > last:
                continue
            req = SimpleNamespace(external_req_id=key, is_finished=lambda: False)
            frame = {"codes": {"audio": rows[t : t + 1]}} if t < len(rows) else None
            part = talker2code2wav_async_chunk(tm, frame, req, is_finished=t == last)
            if part is None:
                assert t < last
                continue
            assert bool(part.meta.finished) == (t == last)
            if part.codes.audio.numel():
                codes = part.codes.audio.reshape(8, -1)
                left = part.meta.left_context_size
                if left:
                    assert torch.equal(codes[:, :left], torch.cat(actual[key], 1)[:, -left:])
                actual[key].append(codes[:, left:])

    for key, rows in streams.items():
        result = SimpleNamespace(multimodal_output={"codes": {"audio": rows}})
        offline = talker2code2wav([SimpleNamespace(finished=True, outputs=[result])])[0]
        assert torch.cat(actual[key], 1).flatten().tolist() == offline["prompt_token_ids"]
        assert "higgs_delay_window" not in tm.request_payload[key]

for flag in (True,False): test_interleaved_stream_matches_offline(25,25,flag)
print("PASS",136,"lengths x 2 EOF modes")
