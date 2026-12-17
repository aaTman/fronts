#!/bin/bash
#SBATCH --job-name=grid_heads_v202
#SBATCH --partition=ai2es
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=/ourdisk/hpc/ai2es/tman/logs/grid_heads_v202_%j_out.txt
#SBATCH --error=/ourdisk/hpc/ai2es/tman/logs/grid_heads_v202_%j_err.txt

# Targets, training and scoring of the three grid heads on the frozen FrontFinder v2.0.2. Submit from the repo root
# on branch feature/grid-heads-oscer, after `check` has passed (docs/grid-heads-oscer.md):
#
#     sbatch scripts/grid_heads/grid_heads_v202.sbatch
#
# Resubmit-safe: a stage is skipped when its output file exists. Delete the file to run the stage again.

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
CONFIG="${CONFIG:-configs/grid_heads_v202.yaml}"
OUT="$(pixi run -e schooner python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['out_dir'])")"
mkdir -p "$OUT"

stage() {
    local name="$1"
    local marker="$2"
    if [ -f "$marker" ]; then
        echo "==== skipping $name (found $marker)"
    else
        echo "==== $(date -u +%FT%TZ) :: $name"
        pixi run -e schooner python scripts/grid_heads/grid_heads_v202.py "$name" --config "$CONFIG"
    fi
}

stage targets "$OUT/arrows.npy"
stage train "$OUT/train_log.json"
stage evaluate "$OUT/metrics.json"
echo "==== $(date -u +%FT%TZ) :: done. Scores: $OUT/metrics.json"
