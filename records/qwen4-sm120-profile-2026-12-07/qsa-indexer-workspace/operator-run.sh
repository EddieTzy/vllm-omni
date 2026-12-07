set -eu
cd "$(dirname "$0")"
mod=/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia
sudo -n docker run --rm --gpus all --ipc host -v "$PWD:/work" -v "$PWD/ops_qsa_indexer.py:$mod/ops/qsa_indexer.py:ro" --entrypoint python3 vllm/vllm-openai:qwen4 /work/check.py
