#!/bin/bash
# Run on sanjay.g's login node, from ~/projects/rdmerge_v3. Submits the gate, then
# four lanes that share the list of 24 units, and three successors per lane (afterany) that resume
# after a 24 h walltime kill. run_cohort_cell.py refuses a base that has no
# logs/GATE_PASSED_<base>, so a base that fails its gate never runs a unit. Finished
# rules are skipped, so a successor with nothing left to do exits at once. Four
# lanes, not five: one of the account's five running slots stays free.
set -eo pipefail
cd "$HOME/projects/rdmerge_v3"
S=code/phase3/scripts/pbs_v3.sh
O=$HOME/projects/rdmerge_v3/logs/pbs/
C=code/phase3/configs
G=$(qsub -N rdm_v3g -l walltime=12:00:00 -o "$O" \
    -v "MANIFEST=$C/twosided_gate_manifest.json,ORCH_STATE=gate.json,ORCH_SENTINEL=_GATE_COMPLETE,POST_CHECK=code/phase3/scripts/check_twosided_gate.py" "$S")
echo "gate $G"
for i in 0 1 2 3; do
  dep="afterany:$G"
  for k in a b c d; do
    J=$(qsub -N "rdm_v3_$i$k" ${dep:+-W "depend=$dep"} -o "$O" \
        -v "MANIFEST=$C/twosided_manifest.json,ORCH_STATE=ts$i.json,ORCH_SENTINEL=_TS${i}_COMPLETE" "$S")
    echo "lane $i$k $J ${dep:-starts now}"
    dep="afterany:$J"
  done
done
