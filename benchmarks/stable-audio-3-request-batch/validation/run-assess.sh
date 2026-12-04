set -eu
cd ~/omni-pr-eval
sudo -n docker run --rm --gpus all -v "$PWD:/work" -v /home/tzy/zyb-fish-pr:/data -e OMP_NUM_THREADS=2 -e HF_HUB_OFFLINE=1 --entrypoint /data/venv-vllm/bin/python tts-runtime:20261117-pinned /work/sa3-b2-verify/assess_clap.py
