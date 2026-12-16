# Higgs Audio v2 eager and graph replay outputs

These are the 1,280 measured responses from the archived B/B2 and E/E2 runs in the [parent directory](../README.md). They exclude warmups and the X sampler variant. Each FLAC losslessly stores the original mono 24 kHz signed 16-bit little-endian PCM, including the complete concatenated client reads for streaming. WAV responses retain decoded samples only.

For example, [E/pcm32-0.flac](E/pcm32-0.flac) is row 0 of group pcm32 in [E.jsonl](../E.jsonl). The row's i indexes texts in [rt_corpus.json](../rt_corpus.json). Each arrivals pair records seconds since request start and byte count. These boundaries describe client reads, including the first two bytes. They do not describe server-side synthesis blocks.

Run `python unpack.py /tmp/higgs-reads` here with FFmpeg available to verify every PCM SHA-256 and extract all 6,536 original streamed reads in order. See [results](../results.txt) for client-side playback deficits and stalls with 100 ms of buffering.
