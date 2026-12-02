#!/bin/bash
# Run on sanjay.g's login node, from ~/projects/rdmerge_v3. Submits the gate, four
# lanes of the 24 units that start only if the gate passes (afterok), and two
# successors per lane (afterany) that resume after a 24 h walltime kill. Finished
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
  dep="afterok:$G"
  for k in a b c; do
    J=$(qsub -N "rdm_v3_$i$k" -W "depend=$dep" -o "$O" \
        -v "MANIFEST=$C/twosided_manifest.json,ORCH_STATE=ts$i.json,ORCH_SENTINEL=_TS${i}_COMPLETE,ORCH_SHARD=$i/4,REQUIRE=logs/GATE_PASSED" "$S")
    echo "lane $i$k $J ($dep)"
    dep="afterany:$J"
  done
done
