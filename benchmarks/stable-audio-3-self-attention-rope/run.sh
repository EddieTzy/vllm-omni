set -eu
cd ~/omni-pr-eval
sudo -n docker run --rm --gpus all --ipc=host -v "$PWD:/work" -v /home/tzy/zyb-fish-pr:/data -w /work/sa3-dec4-rope -e PYTHONPATH=/work/sa3-pr-audio -e OMP_NUM_THREADS=4 -e HF_HUB_OFFLINE=1 --entrypoint /data/venv-vllm/bin/python tts-runtime:20261117-pinned experiment.py > sa3-dec4-rope/results.log 2>&1
