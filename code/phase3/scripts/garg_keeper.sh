#!/bin/bash
# Chains the stages of notes/prereg_garg_2026-12-11.md on the login node, so no
# stage waits on an interactive session. Light: one ls every 5 minutes.
#
#   nohup bash code/phase3/scripts/garg_keeper.sh > logs/garg_keeper.log 2>&1 &
#
# 1. all 8 Part F adapters trained -> gen_garg.py units, 4 unit lanes (offline)
# 2. all 36 adapters trained       -> gen_garg.py eval, 1 eval lane (online),
#                                     measure_garg.py as a CPU job
cd "$HOME/projects/rdmerge_v3" || exit 3
# no set -u before the profile and conda: they read unset variables (pbs_v3.sh)
source /etc/profile >/dev/null 2>&1
module load anaconda3/anaconda >/dev/null 2>&1
source activate /home/sanjay.g/projects/rdmerge/.conda/envs/rdmerge
set -u
export PYTHONNOUSERSITE=1 RDMERGE_ROOT=$PWD
T=results/phase3/lora_train_garg
log() { echo "[$(date '+%F %T')] $*"; }
n_f() { ls $T/*_flores_seed1fx.json $T/*_flores_indep1fx.json 2>/dev/null | wc -l; }
n_all() { ls $T/*.json 2>/dev/null | wc -l; }

log "keeper started, Part F $(n_f)/8, all $(n_all)/36"
until [ "$(n_f)" -ge 8 ]; do sleep 300; done
log "Part F adapters: $(n_f)/8"
python code/phase3/scripts/gen_garg.py units || { log "gen units failed"; exit 1; }
for i in 0 1 2 3; do
  qsub -N garg_u$i -v MANIFEST=code/phase3/configs/garg_units_manifest.json,ORCH_STATE=garg_units_$i.json,ORCH_SENTINEL=_GARG_UNITS_DONE \
       -o "$HOME/projects/rdmerge_v3/logs/pbs/" code/phase3/scripts/pbs_v3.sh
done
log "unit lanes submitted"

until [ "$(n_all)" -ge 36 ]; do sleep 300; done
log "all adapters: $(n_all)/36"
python code/phase3/scripts/gen_garg.py eval || { log "gen eval failed"; exit 1; }
qsub -N garg_ev -v MANIFEST=code/phase3/configs/garg_eval_manifest.json,ORCH_STATE=garg_eval.json,ORCH_SENTINEL=_GARG_EVAL_DONE,ONLINE=1 \
     -o "$HOME/projects/rdmerge_v3/logs/pbs/" code/phase3/scripts/pbs_v3.sh
cat > logs/garg_geo.sh <<'EOF'
#!/bin/bash
#PBS -N garg_geo
#PBS -q workq
#PBS -l select=1:ncpus=8:mem=48gb
#PBS -l walltime=04:00:00
#PBS -j oe
source /etc/profile
module load anaconda3/anaconda
source activate /home/sanjay.g/projects/rdmerge/.conda/envs/rdmerge
export PYTHONNOUSERSITE=1 RDMERGE_ROOT=$HOME/projects/rdmerge_v3 OMP_NUM_THREADS=8
cd $RDMERGE_ROOT && python -u code/phase3/scripts/measure_garg.py
EOF
qsub -o "$HOME/projects/rdmerge_v3/logs/pbs/garg_geo.out" logs/garg_geo.sh
log "eval lane and geometry job submitted; keeper done"
