#!/usr/bin/env bash
#
# The runs behind the README: the real Semantic Drone Dataset, one CUDA GPU.
#
#   bash scripts/run_real.sh /path/to/semantic_drone_dataset.zip
#
# Download the dataset yourself first; its terms do not allow redistribution.
# Results go to artifacts/{real,synthetic}/results and reports/real.
#
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SRC="${1:?usage: run_real.sh DATASET}"
PY="${PY:-.venv/bin/python}"
REAL=(--config configs/real.yaml)
ABLATE=(--config configs/ablate_real.yaml)

export AERIALVIT_RUN_SET=real
$PY scripts/fetch_data.py "${REAL[@]}" --src "$SRC" --force

# trained head against zero-shot models
$PY scripts/train.py "${REAL[@]}" --mode linear --run-name real_linear
$PY scripts/eval.py "${REAL[@]}" --run-name real_linear
$PY scripts/zeroshot_baseline.py "${REAL[@]}" --method both --task-run real_linear

# input resolution, three seeds (1337 is the default)
for size in 448 672; do
    run=(--run-name "real_linear_$size" --set "data.image_size=$size")
    $PY scripts/train.py "${REAL[@]}" --mode linear "${run[@]}"
    $PY scripts/eval.py "${REAL[@]}" "${run[@]}"
done
for seed in 2024 7; do
    for size in 224 448 672; do
        run=(--run-name "real_linear_${size}_s$seed" --set "data.image_size=$size")
        $PY scripts/train.py "${REAL[@]}" --mode linear "${run[@]}" --set "run.seed=$seed"
        $PY scripts/eval.py "${REAL[@]}" "${run[@]}"
    done
done

# trained on synthetic scenes, scored on synthetic and on real photos
(
    export AERIALVIT_RUN_SET=synthetic
    $PY scripts/fetch_data.py --config configs/full.yaml --force
    $PY scripts/train.py --config configs/full.yaml --mode linear --run-name syn_linear
    $PY scripts/eval.py --config configs/full.yaml --run-name syn_linear
)
$PY scripts/eval.py "${REAL[@]}" --run-name syn_to_real \
    --checkpoint artifacts/synthetic/runs/syn_linear/best.pt

# adaptation mode x number of labels, three seeds; then work on the best run
$PY scripts/ablate.py "${ABLATE[@]}"
read -r run checkpoint < <($PY scripts/best_run.py)
best=("${ABLATE[@]}" --run-name "$run" --checkpoint "$checkpoint")
$PY scripts/mine_hard_cases.py "${best[@]}"
$PY scripts/export.py "${best[@]}"
$PY scripts/bench_latency.py "${best[@]}" --iterations 100 --warmup 20

# speed at the higher resolutions, kept apart from the main benchmark
AERIALVIT_RUN_SET=real_hires $PY scripts/bench_latency.py "${REAL[@]}" \
    --run-name real_linear_672 --checkpoint artifacts/real/runs/real_linear_672/best.pt \
    --resolutions 448,672 --batches 1 --iterations 100 --warmup 20

$PY scripts/make_report.py
