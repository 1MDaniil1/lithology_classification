#!/usr/bin/env bash
# Eight independent scratch backbones, each followed by feature-based classifiers.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
TAG=${1:-main_v1}
[[ "$TAG" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid tag' >&2; exit 2; }
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
for dataset in tiles squares4cm; do
  extra=()
  [[ "$dataset" != squares4cm ]] || extra+=(--allow-shared-holes)
  for arch in resnet18 resnet50; do
    batch=16
    [[ "$arch" != resnet50 ]] || batch=8
    for head in linear mlp; do
      name="${TAG}_${dataset}_${arch}_${head}"
      if [[ -f "runs/$name/SUCCESS" ]]; then
        echo "Already completed: $name"
        continue
      fi
      if [[ -e "runs/$name" ]]; then
        echo "Incomplete run exists: runs/$name. Inspect it; use a new tag to restart without overwriting." >&2
        exit 2
      fi
      uv run --frozen python run.py \
        --name "$name" --dataset "$dataset" "${extra[@]}" \
        --backbone "$arch" --init scratch --features cnn --head "$head" \
        --batch "$batch" --workers 2 --device cuda:0 \
        --epochs 200 --patience 10 --lr 1e-3 \
        --augment --balance --trees-and-boost
    done
  done
done
