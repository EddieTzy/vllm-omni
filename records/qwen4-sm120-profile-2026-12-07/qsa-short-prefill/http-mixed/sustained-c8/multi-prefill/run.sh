set -eu
cd "$(dirname "$0")"
parent="$HOME/omni-pr-eval/qwen4-profile"
for arm in "$@"; do
  while true; do
    memory=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    printf '%s %s MiB processes=[%s] before %s\n' "$(date -Is)" "$memory" "$pids" "$arm"
    if [[ -z "$pids" && "$memory" -lt 1024 ]]; then break; fi
    sleep 60
  done
  extra=()
  if [[ "$arm" == b* ]]; then extra=(-v "$PWD/layer.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/qsa.py:ro"); fi
  if [[ "$arm" == diag ]]; then extra=(-v "$PWD/diag.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/qsa.py:ro"); fi
  ctr="q4-http-$arm"
  sudo -n docker run -d --rm --gpus all --name "$ctr" --network host --ipc host -v "$PWD:/work" -v "$parent/weights:/weights:ro" -v "$parent/compile-cache:/root/.cache/vllm" -v "$HOME/omni-pr-eval/q4-moe-ab/flashinfer-cache:/root/.cache/flashinfer" "${extra[@]}" -e HF_HUB_OFFLINE=1 vllm/vllm-openai:qwen4 /weights --host 127.0.0.1 --port 18435 --trust-remote-code --max-model-len 4096 --max-num-seqs 8 --max-num-batched-tokens 16384 --no-enable-prefix-caching --gpu-memory-utilization .85 > /dev/null
  trap 'sudo -n docker stop -t 12 "$ctr" >/dev/null 2>&1 || true' EXIT
  sudo -n docker logs -f "$ctr" > "$arm.log" 2>&1 &
  for i in $(seq 1 180); do
    if curl -fsS http://127.0.0.1:18435/health >/dev/null 2>&1; then break; fi
    sudo -n docker inspect "$ctr" >/dev/null || exit 2
    sleep 3
  done
  sudo -n docker exec "$ctr" python3 /work/client.py "$arm" > "$arm-client.log" 2>&1
  if [[ "$arm" != diag ]]; then sudo -n docker exec "$ctr" python3 /work/burst.py "$arm" > "$arm-burst.log" 2>&1; fi
  sudo -n docker stop -t 12 "$ctr" >/dev/null
  trap - EXIT
done
