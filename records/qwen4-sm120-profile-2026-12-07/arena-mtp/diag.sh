set -eu
cd ~/omni-pr-eval/q4-mtp-arena
for arm in "$@"; do
  opts=()
  if [[ $arm == mtp ]]; then opts=(--speculative-config '{"method":"mtp","num_speculative_tokens":2}'); fi
  ctr=q4-mtp-diag
  sudo -n docker run -d --rm --name "$ctr" --network host --gpus all --ipc host -v "$PWD:/work" -v "$PWD/phase-runner.py:/usr/local/lib/python3.14/dist-packages/vllm/v1/worker/gpu/model_runner.py:ro" -v "$HOME/omni-pr-eval/qwen4-profile/weights:/weights:ro" -v "$HOME/omni-pr-eval/q4-arena/cache:/root/.cache/vllm" -v "$PWD/flashcache:/root/.cache/flashinfer" -e HF_HUB_OFFLINE=1 q4-main:6c22c50e /weights --trust-remote-code --host 127.0.0.1 --port 18435 --max-model-len 8192 --max-num-seqs 32 --gpu-memory-utilization .85 --enable-prefix-caching --profiler-config '{"profiler":"torch","torch_profiler_dir":"/work/traces","torch_profiler_with_stack":false}' "${opts[@]}"
  trap 'sudo -n docker stop -t 12 "$ctr" >/dev/null 2>&1 || true' EXIT
  sudo -n docker logs -f "$ctr" > diag-server.log 2>&1 &
  for i in $(seq 1 240); do
    if curl -sf http://127.0.0.1:18435/health >/dev/null; then break; fi
    sudo -n docker inspect "$ctr" >/dev/null
    sleep 3
  done
  sudo -n docker exec "$ctr" python3 /work/diag-client.py diag

  sudo -n docker stop -t 12 "$ctr"
  trap - EXIT
done
