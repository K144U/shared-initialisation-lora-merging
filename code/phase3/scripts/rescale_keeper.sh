#!/bin/bash
# Runs notes/prereg_rescale_2026-12-15.md on sanjay.g from the login node, so no
# stage waits on an interactive session. Light: a few qstat calls every 10 minutes.
#
#   nohup bash code/phase3/scripts/rescale_keeper.sh > logs/rescale_keeper.log 2>&1 &
#
# Every submission first waits until sanjay.g has no job that is not ours (our
# jobs are named rsc_*). Whatever else runs on the account finishes first.
# 1. gen_rescale.py writes the manifests (it checks every input file).
# 2. the smoke unit (tiny data, results/phase3/rescale_smoke, never analysed);
#    the keeper stops if it does not produce all four rules at all five scales.
# 3. four lanes over the 24 units, each with one successor (afterany) that
#    resumes after a walltime kill; finished rules are skipped.
cd "$HOME/projects/rdmerge_v3" || exit 3
# no set -u before the profile and conda: they read unset variables (pbs_v3.sh)
source /etc/profile >/dev/null 2>&1
module load anaconda3/anaconda >/dev/null 2>&1
source activate /home/sanjay.g/projects/rdmerge/.conda/envs/rdmerge
set -u
export PYTHONNOUSERSITE=1 RDMERGE_ROOT=$PWD
S=code/phase3/scripts/pbs_v3.sh
O=$HOME/projects/rdmerge_v3/logs/pbs/
C=code/phase3/configs
log() { echo "[$(date '+%F %T')] $*"; }

foreign() {   # jobs of sanjay.g, queued or running, that are not ours
  local j name
  for j in $(qselect -u sanjay.g 2>/dev/null); do
    name=$(qstat -f "$j" 2>/dev/null | awk -F' = ' '/Job_Name/ {print $2}')
    case "$name" in rsc_*) ;; *) echo "$j($name)";; esac
  done
}
wait_clear() {
  local f last=""
  while :; do
    f=$(foreign | tr '\n' ' ')
    [ -z "${f// /}" ] && { log "no other job of sanjay.g in the queue"; return 0; }
    [ "$f" != "$last" ] && log "waiting on: $f"
    last=$f
    sleep 600
  done
}
gone() { ! qstat "$1" >/dev/null 2>&1 || qstat -f "$1" 2>/dev/null | grep -q "job_state = F"; }

log "keeper started"
python code/phase3/scripts/gen_rescale.py || { log "generator failed"; exit 1; }

log "smoke: waiting until no other job of sanjay.g is queued or running"
wait_clear
J=$(qsub -N rsc_smoke -l walltime=04:00:00 -o "$O" \
    -v "MANIFEST=$C/rescale_smoke_manifest.json,ORCH_STATE=rescale_smoke.json,ORCH_SENTINEL=_RESCALE_SMOKE_DONE" "$S") \
  || { log "smoke qsub failed"; exit 1; }
log "smoke submitted: $J"
until gone "$J"; do sleep 300; done
python - <<'EOF' || { log "smoke check FAILED; keeper stops, nothing else submitted"; exit 1; }
import json, sys
from pathlib import Path
d = Path("results/phase3/rescale_smoke/llama31_8b__seed1")
ok = (d / "_DONE").exists()
for r in ("wudi_pub", "wudi_cf", "regmean_1e-6", "fw_dare_ties"):
    f = d / f"{r}.json"
    if not f.exists():
        print("missing", f); ok = False; continue
    x = json.loads(f.read_text())
    sc = sorted(float(k) for k in x["nll"])
    print(r, "scales", sc, "selected", x["selected"], "acc at", list(x["acc"]))
    ok &= sc == [0.0625, 0.125, 0.25, 0.5, 1.0] and str(x["selected"]) in x["acc"]
sys.exit(0 if ok else 1)
EOF
log "smoke passed"

log "units: waiting until no other job of sanjay.g is queued or running"
wait_clear
for i in 0 1 2 3; do
  dep=""
  for k in a b; do
    J=$(qsub -N "rsc_$i$k" ${dep:+-W "depend=$dep"} -o "$O" \
        -v "MANIFEST=$C/rescale_manifest.json,ORCH_STATE=rescale_$i.json,ORCH_SENTINEL=_RSC${i}_COMPLETE" "$S") \
      || { log "qsub lane $i$k failed"; exit 1; }
    log "lane $i$k $J ${dep:-starts now}"
    dep="afterany:$J"
  done
done
log "all lanes submitted; keeper done"
