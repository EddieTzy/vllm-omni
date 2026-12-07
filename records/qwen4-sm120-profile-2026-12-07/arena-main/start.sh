set -eu
cd ~/omni-pr-eval/q4-arena
sudo -n docker run -d --rm --name q4-arena-main --network host --gpus all --ipc host -v "$PWD:/work" -v "$PWD/diagnostic.py:/usr/local/lib/python3.14/dist-packages/vllm/v1/worker/gpu/model_runner.py:ro" -v "$HOME/omni-pr-eval/qwen4-profile/weights:/weights:ro" -v "$PWD/cache:/root/.cache/vllm" -e HF_HUB_OFFLINE=1 q4-main:6c22c50e /weights --trust-remote-code --host 127.0.0.1 --port 18435 --max-model-len 8192 --max-num-seqs 32 --gpu-memory-utilization .85 --enable-prefix-caching
sudo -n docker logs -f q4-arena-main > server.log 2>&1
