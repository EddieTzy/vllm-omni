# CosyVoice3 streaming HiFT comparison

The client uses Python, httpx and NumPy. Start a CosyVoice3 streaming server with the indicated base or head codec revision on the same model, runtime, deployment configuration, and GPU. The measured deployment enabled dynamic TensorRT Flow, set Stage 0 capacity to 64 and Stage 1 capacity to 8, and used the same speaker reference every time. Prepare a matching reference WAV and its transcript for both variants. The recorded reference SHA-256 is in protocol.md. The reference recording and model weights are external inputs.

Run this loop once per fresh server boot, in base, head, head, base order. Set BOOT to a unique name for each boot. The client creates one directory per measurement and saves the input text, received chunk timeline and final PCM. The output format is 24000 Hz mono signed 16-bit little endian.

```bash
mkdir -p results
for c in 1 4 8 16; do
  python3 benchmark.py --port 18988 --label "$BOOT-c$c" --model cv3-profile \
    --reference-wav "$REF_WAV" --reference-text "$REF_TEXT" --output-dir results \
    --concurrency "$c" --count 64 --corpus public-corpus.json \
    --omit-request-seed --request-timeout 360
done
```

Each launch warms one wave, drains it, then measures 64 interleaved EN/ZH requests in fixed waves. This matches the Higgs RTX screening client's scheduling and measurement scope. Throughput includes writing PCM to client-local storage. Compute mean request RTF as mean(elapsed_seconds/audio_seconds), then average each boot's metric over the two boots for the same variant.

