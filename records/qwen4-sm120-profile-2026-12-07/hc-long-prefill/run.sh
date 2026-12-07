set -eu
cd ~/omni-pr-eval/q4-hc-long
ctr=q4-hc-online
restore() {
  sudo -n docker stop -t 10 "$ctr" >/dev/null 2>&1 || true

}
trap restore EXIT

for arm in a1 b1 b2 a2; do
  extra=()
  if [[ $arm == b* ]]; then extra=(-v "$PWD/candidate.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/hyperconnection.py:ro"); fi
  sudo -n docker run -d --rm --gpus all --ipc host --network host --name "$ctr" -v "$PWD:/work" -v "$HOME/omni-pr-eval/qwen4-profile/weights:/weights:ro" -v "$HOME/omni-pr-eval/qwen4-profile/compile-cache:/root/.cache/vllm" -v "$HOME/omni-pr-eval/q4-moe-ab/flashinfer-cache:/root/.cache/flashinfer" "${extra[@]}" -e HF_HUB_OFFLINE=1 vllm/vllm-openai:qwen4 /weights --host 127.0.0.1 --port 18435 --trust-remote-code --max-model-len 4096 --max-num-seqs 32 --max-num-batched-tokens 16384 --no-enable-prefix-caching --gpu-memory-utilization .85
  sudo -n docker logs -f "$ctr" > "$arm.log" 2>&1 &
  for i in $(seq 1 180); do
    if curl -fsS http://127.0.0.1:18435/health >/dev/null 2>&1; then break; fi
    sudo -n docker inspect "$ctr" >/dev/null
    sleep 3
  done
  sudo -n docker exec "$ctr" python3 /work/client.py > "$arm.jsonl"
  sudo -n docker stop -t 12 "$ctr"
done
