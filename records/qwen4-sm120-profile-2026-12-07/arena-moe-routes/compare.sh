set -eu
cd ~/omni-pr-eval/q4-arena-routes
sudo -n docker run --rm --gpus all --ipc host -v "$PWD:/work" --entrypoint python3 q4-main:6c22c50e /work/replay.py > replay.log 2>&1
tool=/opt/nvidia/nsight-compute/2025.3.1
sudo -n docker run --rm --gpus all --ipc host -v "$PWD:/work" -v "$tool:$tool:ro" --entrypoint "$tool/ncu" q4-main:6c22c50e --profile-from-start off --kernel-name 'regex:.*sm120_fp8_fp4_gemm.*' --metrics dram__bytes_op_read.sum,dram__bytes_op_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum --cache-control all --csv --page raw --log-file /work/ncu.csv --export /work/ncu-report --force-overwrite python3 /work/counters.py > counters.log 2>&1
