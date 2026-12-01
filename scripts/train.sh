#!/bin/sh
# Train the four reward models, one after another, with one config.
# Usage: sh scripts/train.sh [config]    (default configs/full.json; configs/smoke.json
# trains tiny models on CPU in about two minutes)
set -e
config=${1:-configs/full.json}
for mode in acrm helpful safety combined; do
  python -m acrm.train --config "$config" --mode "$mode"
done
