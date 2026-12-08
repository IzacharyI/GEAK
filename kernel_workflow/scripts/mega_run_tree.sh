#!/bin/bash
# A clean workflow tree for one mode=mega run: a detached git worktree of COMMIT at DEST with every file that holds
# results of earlier runs removed, so no agent of the run can read them (D38). Development continues in the main
# checkout without touching a live run, which reads its role files and knowledge from this tree.
#   bash mega_run_tree.sh <commit> <dest>      ->  prints the run's workflow_dir (<dest>/kernel_workflow)
set -euo pipefail
COMMIT=${1:?commit}; DEST=${2:?dest}
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
git -C "$REPO" worktree add -q --detach "$DEST" "$COMMIT"
# Result-bearing files: the run log and the evidence tables of earlier runs.
rm -f "$DEST/kernel_workflow/docs/mega/RUNS.md" "$DEST/kernel_workflow/docs/mega/LEAN.md"
git -C "$DEST" rev-parse --short HEAD > "$DEST/.mega_run_commit"
echo "$DEST/kernel_workflow"
