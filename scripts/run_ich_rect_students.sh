#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export ICH_SPLITS="${ICH_SPLITS:-$PWD/data/folds/rsna_ich_fixed_val_v7.csv}"
while systemctl --user is-active --quiet ich-rect576-pseudolabels-v7.service; do
    sleep 30
done
.venv/bin/python -c 'from skp.toolbox.ich_rect_teachers import WORK; import json; assert json.loads((WORK/"pseudolabels/completion.json").read_text())["status"] == "complete"'
for family in convnext coatnet maxxvitv2; do
    .venv/bin/python scripts/run_ich_series_sampling_experiments.py \
        --config "rsna_ich_${family}_rect576_aux_v7" --epochs 50 \
        --tag "v7_rect576_aux_${family}"
done
for family in convnext coatnet maxxvitv2; do
    .venv/bin/python scripts/evaluate_ich_rect_student.py "$family" \
        "experiments/rsna_ich_${family}_rect576_aux_v7/series_e050_p0.5_seed88_v7_rect576_aux_${family}"
done
