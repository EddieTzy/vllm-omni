set -eu
cd ~/omni-pr-eval/q4-arena-routes
sudo -n docker run -d --rm --name q4-route-probe --network host --gpus all --ipc host -v "$PWD:/work" -v "$PWD/probe-experts.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:ro" -v "$PWD/probe-runner.py:/usr/local/lib/python3.14/dist-packages/vllm/v1/worker/gpu/model_runner.py:ro" -v "$HOME/omni-pr-eval/qwen4-profile/weights:/weights:ro" -v "$HOME/omni-pr-eval/q4-arena/cache:/root/.cache/vllm" -e HF_HUB_OFFLINE=1 q4-main:6c22c50e /weights --trust-remote-code --host 127.0.0.1 --port 18435 --max-model-len 8192 --max-num-seqs 32 --gpu-memory-utilization .85 --enable-prefix-caching --profiler-config '{"profiler":"torch","torch_profiler_dir":"/work/traces","torch_profiler_with_stack":false}' 
trap 'sudo -n docker stop -t 10 q4-route-probe >/dev/null 2>&1 || true' EXIT
sudo -n docker logs -f q4-route-probe > trace-server.log 2>&1 &
for i in $(seq 1 180); do
    if curl -sf http://127.0.0.1:18435/health >/dev/null; then break; fi
    sudo -n docker inspect q4-route-probe >/dev/null
    sleep 3
done
sudo -n docker exec q4-route-probe python3 /work/capture.py
