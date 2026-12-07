set -eu
cd ~/omni-pr-eval/qwen4-profile
sudo -n docker run --rm --name qwen4-baseline-profile --gpus all --ipc host -v "$PWD:/work" -v "$PWD/compile-cache:/root/.cache/vllm" -e HF_HUB_OFFLINE=1 --entrypoint python3 vllm/vllm-openai:qwen4 /work/profile_model.py > run.log 2>&1
