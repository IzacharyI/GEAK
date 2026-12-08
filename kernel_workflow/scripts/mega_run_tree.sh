#!/bin/bash
# A sealed workflow tree for one mode=mega run (D38, D45). GEAK's agents run as root, so nothing is hidden by
# permissions; the tree is built so that it does not lead anywhere else:
#   - an exported copy of COMMIT (git archive): no .git, so `git log` cannot show the main checkout's history;
#   - without docs/mega (run logs), tests, the experiment instruments, the MegaMoE expert skills/workflow
#     (validated targets for this family of cases), and without any mention of the run logs;
#   - refused if a mention survives.
# Put DEST inside the run's own directory (not beside other runs).
#   bash mega_run_tree.sh <commit> <dest>      ->  prints the run's workflow_dir (<dest>/kernel_workflow)
set -euo pipefail
COMMIT=${1:?commit}; DEST=${2:?dest}
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
[ -e "$DEST" ] && { echo "mega_run_tree: $DEST exists" >&2; exit 1; }
mkdir -p "$DEST"
git -C "$REPO" archive "$COMMIT" | tar -x -C "$DEST"
KW="$DEST/kernel_workflow"
rm -rf "$KW/docs/mega" "$KW/tests" "$KW/scripts/mega_cases" \
       "$KW/scripts/mega_ledger.py" "$KW/scripts/mega_gpu_sampler.py" "$KW/scripts/mega_run_tree.sh" \
       "$DEST"/perf_knowledge/expert_skills/skills/megamoe_* "$DEST/perf_knowledge/expert_skills/expert_workflows/mega_fusion"
# Pointers to the run logs (they are not in the tree; an agent that follows one goes looking elsewhere).
sed -i -e 's# *Design and evidence: `docs/mega/LEAN.md`\.##' -e 's#; docs/mega/LEAN.md)#)#' "$KW/README.md"
sed -i -e 's# (docs/mega/LEAN.md)##' "$KW/kernel_lane.js"
if grep -rIl -e 'RUNS\.md' -e 'LEAN\.md' -e 'docs/mega' -e 'mega_runs' -e 'cc_runs' -e 'mega_vault' "$DEST" >&2; then
  echo "mega_run_tree: the files above still point at run logs or earlier runs" >&2; exit 1
fi
echo "$COMMIT" > "$DEST/.mega_run_commit"
echo "$KW"
