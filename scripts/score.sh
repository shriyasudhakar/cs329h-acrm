#!/bin/sh
# Score data with each of the four trained models. Extra arguments go to acrm.score.
# Usage:
#   sh scripts/score.sh                  evaluation sets (pku_test, single_fit,
#                                        single_eval, hh_test)
#   sh scripts/score.sh --sets pku_val bon_candidates \
#       --candidates outputs/best_of_n_n64/candidates.jsonl
#                                        validation responses and best-of-N candidates
# RUNS sets the training output dir (default checkpoints/full).
set -e
runs=${RUNS:-checkpoints/full}
for mode in acrm helpful safety combined; do
  python -m acrm.score --run-dir "$runs/$mode" "$@"
done
