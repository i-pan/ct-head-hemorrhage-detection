#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet ich-rect576-teachers-v7.service; do
    sleep 30
done
.venv/bin/python scripts/export_ich_rect_teacher_masks.py bind
.venv/bin/torchrun --standalone --nproc-per-node=2 scripts/export_ich_rect_teacher_masks.py export
.venv/bin/python scripts/export_ich_rect_teacher_masks.py finish
