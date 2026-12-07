set -eu
cd ~/omni-pr-eval/q4-moe-ab
parent="$HOME/omni-pr-eval/qwen4-profile"
sudo -n docker run --rm --name "q4-moe-routes" --gpus all --ipc host -v "$PWD:/work" -v "$parent/weights:/weights:ro" -v "$parent/compile-cache:/root/.cache/vllm" -v "$PWD/flashinfer-cache:/root/.cache/flashinfer" -e HF_HUB_OFFLINE=1 --entrypoint python3 vllm/vllm-openai:qwen4 /work/routes.py > routes.log 2>&1
