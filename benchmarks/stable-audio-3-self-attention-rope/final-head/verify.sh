set -eu
cd ~/omni-pr-eval
d=sa3-rope-final
src=sa3-pr-audio
file=vllm_omni/diffusion/models/stable_audio_3/stable_audio_3_transformer.py
run() {
    local arm=$1
    shift
    sudo -n docker run --rm --gpus all --ipc=host -v "$PWD:/work" -v /home/tzy/zyb-fish-pr:/data -v "$PWD/$d/$arm.py:/work/$src/$file:ro" -v "$PWD/sa3-replay-cache:/tmp/torchinductor_root" -w /work -e PYTHONPATH=/work/$src -e OMP_NUM_THREADS=2 -e HF_HUB_OFFLINE=1 --entrypoint /data/venv-vllm/bin/python tts-runtime:20261117-pinned -P "$@"
}
run candidate -m pytest -q /work/$d/tests > "$d/tests.log" 2>&1
for arm in baseline candidate; do
    run "$arm" /work/$d/capture_dit.py "$arm" > "$d/profile-$arm.log" 2>&1
done
