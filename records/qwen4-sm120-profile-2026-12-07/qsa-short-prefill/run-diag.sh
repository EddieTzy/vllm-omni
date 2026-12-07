set -eu
cd ~/omni-pr-eval/q4-dense-short
parent="$HOME/omni-pr-eval/qwen4-profile"
for arm in "$@"; do
    extra=()
    if [[ "$arm" == b* ]]; then extra=(-v "$PWD/diagnostic.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/qsa.py:ro"); fi
    sudo -n docker run --rm --gpus all --name "q4-qsa-$arm" --ipc host -v "$PWD:/work" -v "$parent/weights:/weights:ro" -v "$parent/compile-cache:/root/.cache/vllm" -v "$HOME/omni-pr-eval/q4-moe-ab/flashinfer-cache:/root/.cache/flashinfer" "${extra[@]}" -e HF_HUB_OFFLINE=1 --entrypoint python3 vllm/vllm-openai:qwen4 /work/diag_bench.py "$arm" > "$arm.log" 2>&1
done
