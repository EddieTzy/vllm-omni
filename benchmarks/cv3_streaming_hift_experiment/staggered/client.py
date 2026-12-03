"""Bounded streaming screening, not a full quality or acceptance evaluation."""
import argparse
import asyncio
import json
import pathlib
import time

import httpx
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--port', type=int, required=True)
parser.add_argument('--label', required=True)
parser.add_argument('--schedule', type=pathlib.Path, required=True)

parser.add_argument('--corpus',type=pathlib.Path)
parser.add_argument('--omit-request-seed',action='store_true')
parser.add_argument('--request-timeout',type=float,default=180)
arguments = parser.parse_args()
output = pathlib.Path('/data/results') / arguments.label
output.mkdir(exist_ok=False)
texts = [
    'The library opens at nine in the morning. Please bring your membership card.',
    'We can discuss the delivery schedule tomorrow after the team meeting.',
    'A gentle breeze moved through the garden while the children played nearby.',
    '图书馆每天上午九点开放，请记得携带你的借阅卡。',
    '我们可以在明天的团队会议结束后，讨论具体的送货时间。',
    '微风轻轻吹过花园，孩子们正在旁边开心地玩耍。',
]

if arguments.corpus:
    texts=json.loads(arguments.corpus.read_text())['texts']
import base64
ref_audio = 'data:audio/wav;base64,' + base64.b64encode(pathlib.Path('/ref.wav').read_bytes()).decode()

async def request_audio(client, request_number, warmup, concurrency):
    payload = dict(model='cv3-profile', ref_audio=ref_audio, ref_text='and sometimes I pronounce the words wrong and people cannot get what I mean',
                   input=texts[request_number % len(texts)], seed=42,
                   response_format='pcm', stream=True,stream_format='audio')
    if arguments.omit_request_seed:
        payload.pop('seed')
    start = time.perf_counter()
    first_audio_seconds = None
    blocks = []
    chunk_arrivals = []
    async with client.stream('POST', f'http://127.0.0.1:{arguments.port}/v1/audio/speech',
                             json=payload) as response:
        response.raise_for_status()
        assert response.headers.get("content-type", "").startswith("audio/"), response.headers
        async for block in response.aiter_bytes():
            if block and first_audio_seconds is None:
                first_audio_seconds = time.perf_counter() - start
            blocks.append(block)
            if block:
                chunk_arrivals.append(dict(seconds=time.perf_counter()-start,bytes=len(block)))
    seconds = time.perf_counter() - start
    pcm = b''.join(blocks)
    assert pcm and len(pcm) % 2 == 0
    if not warmup:
        (output / f'c{concurrency}-{request_number:03d}.pcm').write_bytes(pcm)
    return dict(request_number=request_number, text=payload['input'], bytes=len(pcm),
                audio_seconds=len(pcm) / 2 / 24000, elapsed_seconds=seconds,
                ttfa_seconds=first_audio_seconds,chunk_arrivals=chunk_arrivals)


async def main():
    offsets = json.loads(arguments.schedule.read_text())
    async with httpx.AsyncClient(timeout=arguments.request_timeout, trust_env=False) as client:
        await asyncio.gather(*(request_audio(client, i, True, 'warmup') for i in range(8)))
        measured_start_ns = time.monotonic_ns()
        start = time.perf_counter()

        async def send(i, offset):
            await asyncio.sleep(max(0., start + offset - time.perf_counter()))
            sent = time.perf_counter() - start
            row = await request_audio(client, i, False, 'poisson')
            row.update(scheduled_seconds=offset, launched_seconds=sent)
            return row

        rows = await asyncio.gather(*(send(i, t) for i, t in enumerate(offsets)))
        wall = time.perf_counter() - start
    summary = dict(measured_start_ns=measured_start_ns, measured_end_ns=time.monotonic_ns(), requests=len(rows), wall_seconds=wall,
                   audio_seconds_per_second=sum(r['audio_seconds'] for r in rows)/wall,
                   mean_request_rtf=np.mean([r['elapsed_seconds']/r['audio_seconds'] for r in rows]),
                   ttfa_p95_seconds=np.quantile([r['ttfa_seconds'] for r in rows], .95),
                   mean_elapsed_seconds=np.mean([r['elapsed_seconds'] for r in rows]),
                   max_launch_delay_seconds=max(r['launched_seconds']-r['scheduled_seconds'] for r in rows))
    (output/'result.json').write_text(json.dumps(dict(summary=summary, requests=rows), ensure_ascii=False))
    print(json.dumps(summary))


asyncio.run(main())
