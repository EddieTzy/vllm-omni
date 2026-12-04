set -eu
cd ~/omni-pr-eval
d=sa3-rope-load
src=sa3-pr-audio
file=vllm_omni/diffusion/models/stable_audio_3/stable_audio_3_transformer.py
python3 "$d/build.py" "$1" "$2"
sudo -n docker run -d --rm --name sa3-rope-load-http --gpus all --network host --ipc=host -v "$PWD:/work" -v /home/tzy/zyb-fish-pr:/data -v "$PWD/$d/transformer-$2.py:/work/$src/$file:ro" -v "$PWD/$d/pipeline-$2.py:/work/$src/vllm_omni/diffusion/models/stable_audio_3/pipeline_stable_audio_3.py:ro" -v "$PWD/sa3-replay-cache:/tmp/torchinductor_root" -w /work/$src -e PYTHONPATH=/work/$src -e OMP_NUM_THREADS=4 -e HF_HUB_OFFLINE=1 --entrypoint /data/venv-vllm/bin/vllm tts-runtime:20261117-pinned serve /work/sa3-base --omni --model-class-name StableAudio3Pipeline --enforce-eager --trust-remote-code --host 127.0.0.1 --port 18789 >/dev/null
trap 'sudo -n docker stop -t 10 sa3-rope-load-http >/dev/null 2>&1 || true' EXIT
sudo -n docker logs -f sa3-rope-load-http > "$d/server-$2.log" 2>&1 &
for i in $(seq 1 230); do
    if curl -fsS http://127.0.0.1:18789/v1/models >/dev/null 2>&1; then python3 -I "$d/client.py" "$1" "$2" > "$d/http-$2.log" 2>&1; exit $?; fi
    sudo -n docker inspect sa3-rope-load-http >/dev/null 2>&1 || exit 2
    sleep 3
done
exit 3
