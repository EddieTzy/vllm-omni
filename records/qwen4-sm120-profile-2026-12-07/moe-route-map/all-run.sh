set -eu
cd "$(dirname "$0")"
old="$HOME/omni-pr-eval/q4-grouped-vYmDjYEF"
mod=/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/fused_moe.py
sudo -n docker run --rm --gpus all --ipc host -v "$PWD:/work" -v "$old/replay.py:/work/replay.py:ro" -v "$old/decode-routes.npz:/work/decode-routes.npz:ro" -v "$PWD/fused-proto.py:$mod:ro" --entrypoint python3 vllm/vllm-openai:qwen4 /work/all_layers.py
