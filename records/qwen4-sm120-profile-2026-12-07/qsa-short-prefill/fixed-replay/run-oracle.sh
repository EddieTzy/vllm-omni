set -eu
cd ~/omni-pr-eval/q4-fixed-replay
p="$HOME/omni-pr-eval/qwen4-profile"
echo stock > mode.txt
sudo -n docker run --rm --gpus all --name q4-fixed-replay --ipc host -v "$PWD:/work" -v "$HOME/omni-pr-eval/q4-validation/dataset.json:/work/dataset.json:ro" -v "$p/weights:/weights:ro" -v "$p/compile-cache:/root/.cache/vllm" -v "$HOME/omni-pr-eval/q4-moe-ab/flashinfer-cache:/root/.cache/flashinfer" -v "$PWD/oraclemodel.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/qsa.py:ro" -e HF_HUB_OFFLINE=1 -e FIXED_MODE_FILE=/work/mode.txt --entrypoint python3 vllm/vllm-openai:qwen4 /work/oracle.py > oracle.log 2>&1
