#!/usr/bin/env bash
# scripts/run_benchmark.sh
# Reproducible, resumable GPU benchmark runner for PURM & Gated-FiLM on sequence-disjoint KITTI.
# Usage:
#   DATA_ROOT=data/kitti_seq_disjoint OUT_ROOT=experiments_p1_seq bash scripts/run_benchmark.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python3}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data/kitti_seq_disjoint}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/experiments_p1_seq}"
EPOCHS="${EPOCHS:-25}"
WORKERS="${WORKERS:-8}"

mkdir -p "${OUT_ROOT}/eval_jsons/seed42" "${OUT_ROOT}/eval_jsons/seed43" "${OUT_ROOT}/eval_jsons/seed44" \
         "${OUT_ROOT}/robustness" "${OUT_ROOT}/figures"

is_gated() {
  case "$1" in
    gated_pir|film_res|gated_film|purm_pointpillar|second_purm|second_purm_v2|centerpoint_purm|voxel_rcnn_purm|gated_film_radaug|purm_pointpillar_radaug) return 0 ;;
    *) return 1 ;;
  esac
}

train_and_eval() {
  local variant="$1" seed="$2" bs="$3" lr="$4" use_bf16="$5" run_robust="$6"
  local r_tag=""
  if is_gated "$variant"; then r_tag="_r30"; fi
  local ckpt="${OUT_ROOT}/${variant}${r_tag}_seed${seed}/checkpoint_epoch_${EPOCHS}.pth"
  local eval_json="${OUT_ROOT}/eval_jsons/seed${seed}/${variant}.json"

  local extra_flags=()
  if [ "$use_bf16" = "1" ]; then extra_flags+=(--bf16); fi
  if [[ "$variant" == *_radaug ]]; then extra_flags+=(--rad_aug --rad_aug_prob 0.5); fi

  if [ ! -f "$ckpt" ]; then
    "$PYTHON" -u tools/train_unified.py \
      --variant "$variant" --data_path "$DATA_ROOT" --out_root "$OUT_ROOT" \
      --epochs "$EPOCHS" --batch_size "$bs" --lr "$lr" --workers "$WORKERS" \
      --seed "$seed" --r_ref 30.0 --scheduler onecycle --save_interval 5 "${extra_flags[@]}"
  fi
  if [ ! -f "$eval_json" ]; then
    "$PYTHON" -u tools/eval_unified_kitti.py \
      --variant "$variant" --ckpt "$ckpt" --data_path "$DATA_ROOT" --out_json "$eval_json"
  fi
  if [ "$run_robust" = "1" ]; then
    local rob_json="${OUT_ROOT}/robustness/${variant}.json"
    if [ ! -f "$rob_json" ]; then
      "$PYTHON" -u tools/eval_radiometric_robustness.py \
        --variant "$variant" --ckpt "$ckpt" --data_path "$DATA_ROOT" --out_json "$rob_json"
    fi
  fi
  "$PYTHON" tools/aggregate_results.py \
    --eval_dir "${OUT_ROOT}/eval_jsons" \
    --robust_dir "${OUT_ROOT}/robustness" \
    --out_md "${OUT_ROOT}/BENCHMARK_SUMMARY.md" || true
}

# 1. PointPillars ablations, external baselines & RadAug (seed 42)
for v in baseline direct_pir bounded_pir fusion6 se_fusion intensity_hist gated_film purm_pointpillar baseline_radaug gated_film_radaug purm_pointpillar_radaug; do
  run_rob=1
  if [[ "$v" == "bounded_pir" || "$v" == "fusion6" ]]; then run_rob=0; fi
  train_and_eval "$v" 42 16 0.003 1 "$run_rob"
done

# 2. Sparse 3D SECOND (Baseline, PURM-Voxel v1, stabilized PURM-Voxel v2)
for v in second_baseline second_purm second_purm_v2; do
  train_and_eval "$v" 42 16 0.003 1 1
done

# 3. Anchor-Free CenterPoint (pure FP32 to prevent BF16 sigmoid clamp overflow in FocalLossCenterNet)
train_and_eval "centerpoint_baseline" 42 8 0.002 0 1
train_and_eval "centerpoint_purm"     42 8 0.002 0 1

# 4. Multi-seed variance audits (seeds 43 & 44) across 6 core models
for seed in 43 44; do
  for v in baseline gated_film purm_pointpillar purm_pointpillar_radaug second_baseline second_purm_v2; do
    train_and_eval "$v" "$seed" 16 0.003 1 0
  done
done

"$PYTHON" tools/plot_p0_figures.py \
  --eval-dir "${OUT_ROOT}/eval_jsons/seed42" \
  --robust-dir "${OUT_ROOT}/robustness" \
  --iou 07 \
  --out-dir "${OUT_ROOT}/figures"
