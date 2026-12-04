set -eu
cd ~/omni-pr-eval
d=sa3-b2-verify
src=sa3-pr-audio
file=vllm_omni/diffusion/models/stable_audio_3/stable_audio_3_transformer.py
cap=1
if [ "$1" = candidate ]; then cap=2; fi
printf 25 > "$d/schedule"
cat "$src/vllm_omni/diffusion/sched/request_scheduler.py" "$d/instrument.py" > "$d/scheduler.py"
sudo -n docker run -d --rm --name sa3-b2-quality --gpus all --network host --ipc=host -v "$PWD:/work" -v /home/tzy/zyb-fish-pr:/data -v "$PWD/sa3-b2-final/candidate.py:/work/$src/vllm_omni/diffusion/models/stable_audio_3/pipeline_stable_audio_3.py:ro" -v "$PWD/sa3-b2-final/registry.py:/work/$src/vllm_omni/diffusion/registry.py:ro" -v "$PWD/sa3-rope-final/candidate.py:/work/$src/$file:ro" -v "$PWD/$d/scheduler.py:/work/$src/vllm_omni/diffusion/sched/request_scheduler.py:ro" -v "$PWD/sa3-replay-cache:/tmp/torchinductor_root" -w /work/$src -e PYTHONPATH=/work/$src -e OMP_NUM_THREADS=4 -e HF_HUB_OFFLINE=1 --entrypoint /data/venv-vllm/bin/vllm tts-runtime:20261117-pinned serve /work/sa3-base --omni --model-class-name StableAudio3Pipeline --max-num-seqs "$cap" --request-batch-max-wait-ms 25 --enforce-eager --trust-remote-code --host 127.0.0.1 --port 18789 >/dev/null
trap 'sudo -n docker stop -t 10 sa3-b2-quality >/dev/null 2>&1 || true' EXIT
sudo -n docker logs -f sa3-b2-quality > "$d/server-$2.log" 2>&1 &
for i in $(seq 1 230); do
    if curl -fsS http://127.0.0.1:18789/v1/models >/dev/null 2>&1; then python3 -I "$d/client.py" "$1" "$2" > "$d/http-$2.log" 2>&1; exit $?; fi
    sudo -n docker inspect sa3-b2-quality >/dev/null 2>&1 || exit 2
    sleep 3
done
exit 3
