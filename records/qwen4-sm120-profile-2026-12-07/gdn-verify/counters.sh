set -eu
cd ~/omni-pr-eval/q4-mtp-gdn
tool=/opt/nvidia/nsight-compute/2025.3.1
sudo -n docker run --rm --gpus all --ipc host -v "$PWD:/work" -v "$tool:$tool:ro" --entrypoint "$tool/ncu" q4-main:6c22c50e --profile-from-start off --kernel-name 'regex:.*gdn_decode_post_conv_mtp_kernel.*' --metrics dram__bytes_op_read.sum,dram__bytes_op_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum --cache-control all --csv --page raw --log-file /work/ncu.csv --export /work/gdn-width --force-overwrite python3 /work/bench.py counters
