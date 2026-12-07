# Avoid serializing the complete vocabulary on first logprob token conversion

Target: vllm-project/vllm, Python logprob token rendering with a native Hugging Face Tokenizer backend. The current get_leading_space_marker calls backend.to_str(), then json.loads() materializes the whole tokenizer in Python to inspect three pipeline components. Both operations traverse the vocabulary and BPE merges. The result is cached on the tokenizer wrapper. The candidate reads the native pre-tokenizer, normalizer and decoder states directly, reuses the existing marker recognition, and retains full serialization for other adapters or unavailable component state.

The production caller measured is convert_ids_list_to_tokens(), used from vllm/v1/engine/logprobs.py. The timer starts after tokenizer construction and input encoding, and includes decoding the individual token strings. No inference server, GPU, sampling, network or tokenization time is included. Qwen4 uses the official tokenizer-compat/tokenizer.json for this test; the default tiktoken path is outside this claim.

## Results

AMD EPYC 9V74 CPU, Python 3.12, tokenizers 0.23.3, transformers 5.26.0.

| Model / backend | Vocabulary IDs | Cache-miss median, baseline → candidate | Peak traced Python allocation, baseline → candidate |
|---|---:|---:|---:|
| Qwen4-35B-A3B-FP8, HF compatibility tokenizer | 248077 | 301.74 → 0.032 ms | 100.55 MiB → 2.77 KiB |
| Qwen3-4B | 151669 | 160.94 → 0.036 ms | 57.12 MiB → 2.81 KiB |
| TinyLlama-1.1B-Chat-v1.0 | 32000 | 41.66 → 0.060 ms | 19.97 MiB → 3.17 KiB |

Each timing arm used seven explicit marker-cache misses and 101 warm-cache calls. Fresh-process first-call timings used four independent starts per arm in ABBA/ABBA order on Qwen4: median 384.24 → 0.185 ms. Warm Qwen4 medians were 0.01955 → 0.01988 ms. Memory runs were separate and report tracemalloc peaks, not total process RSS. The benefit is once per wrapper when the marker is first requested.

All 431746 vocabulary IDs across the three tokenizers returned identical token strings and marker decisions. Eight standalone boundary cases passed, including nested Metaspace, Prepend/Strip, a missing decoder, non-native adapters and missing backends. Five isolated pytest cases passed (the proposed regression test and four existing parametric decoder checks from upstream). The isolated harness executes the real vLLM functions and Transformers wrapper, replacing only a type annotation import to avoid importing the entire engine. A full upstream test run and HTTP TTFT measurement have not been performed.

## Reproduction

Apply main.patch in a checkout of vllm-project/vllm at 185893da3e8e. For the standalone harness, save the original vllm/tokenizers/detokenizer_utils.py as stock.py and its patched version as candidate.py next to bench.py. Install the dependency versions above in a scratch Python environment. Place these tokenizer files at /tmp/q4-tokenizer-0.json, -1.json and -2.json respectively:

- Qwen/Qwen4-35B-A3B-FP8 at 4d35041fcd017a5608bd83bb65388757919d029c, tokenizer-compat/tokenizer.json.
- Qwen/Qwen3-4B at 1cfa9a7208912126459214e8b04321603b3df60c, tokenizer.json.
- TinyLlama/TinyLlama-1.1B-Chat-v1.0 at fe8a4ea1ffedaf415f4da2f062534de366a451e6, tokenizer.json.

Run bench.py MODEL_FILE stock cpu-time, then candidate cpu-time, and repeat with memory as the last argument. Run first-call.py with the arm name in separate processes, parity.py for whole-vocabulary checks, and run-regression.py with the original upstream tests/detokenizer/test_leading_space_tokens.py path. Raw measurements, vocabulary SHA256 values and output digest comparisons accompany this record.
