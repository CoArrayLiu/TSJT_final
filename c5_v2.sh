#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_root"

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$repo_root/src${PYTHONPATH:+:${PYTHONPATH}}"

configs=(
  configs/c5_v2/chengdu_to_shenzhen.yaml
  configs/c5_v2/shenzhen_to_chengdu.yaml
  configs/c5_v2/metrla_to_pemsbay.yaml
  configs/c5_v2/pemsbay_to_metrla.yaml
)

for config in "${configs[@]}"; do
  echo "[C5-v2] running $config"
  python -m tsjt_c5_v2.run --config "$config"
done
