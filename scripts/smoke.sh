#!/bin/sh
# Quickstart: run training, scoring and evaluation at tiny scale on CPU to check the
# setup works (the numbers are meaningless). Takes about 3 minutes on a laptop, plus
# dataset downloads on the first run. Uses a tiny random model, so no GPU or Hugging
# Face login is needed. Writes to checkpoints/smoke, outputs/smoke_scores and
# outputs/smoke_results.
# Usage: sh scripts/smoke.sh
set -e
sh scripts/train.sh configs/smoke.json
RUNS=checkpoints/smoke sh scripts/score.sh --out-dir outputs/smoke_scores --max-pairs 64
python -m acrm.evaluate --scores-dir outputs/smoke_scores --out-dir outputs/smoke_results
