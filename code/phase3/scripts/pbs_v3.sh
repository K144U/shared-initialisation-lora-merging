#!/bin/bash
#PBS -N rdm_v3
#PBS -q gpu
#PBS -l select=1:ncpus=1:ngpus=1:mem=60gb
#PBS -l walltime=24:00:00
#PBS -j oe

# Launcher for notes/prereg_twosided_2026-12-02.md on sanjay.g, tree
# ~/projects/rdmerge_v3. The old ~/projects/rdmerge tree is only read (its conda
# env). Nothing on the student account is touched: PROTECT_USERS keeps our cells
# off any card that carries one of its processes.
#
#   qsub -v MANIFEST=code/phase3/configs/twosided_manifest.json,ORCH_STATE=ts0.json,ORCH_SHARD=0/4 \
#        -o ~/projects/rdmerge_v3/logs/pbs/ code/phase3/scripts/pbs_v3.sh
set -o pipefail
export PROJECT_ROOT=$HOME/projects/rdmerge_v3
export RDMERGE_ROOT=$PROJECT_ROOT
cd "$PROJECT_ROOT" || exit 3
mkdir -p logs/pbs logs/orch

# No `set -u` before this: the system profile and conda read unset variables, and
# the job then exits at once with an empty log (17843, 2026-12-02).
source /etc/profile
module load anaconda3/anaconda cuda12.2/toolkit/12.2.2 cudnn/9.14
source activate /home/sanjay.g/projects/rdmerge/.conda/envs/rdmerge
set -u
export PYTHONNOUSERSITE=1
export HF_HOME=$PROJECT_ROOT/cache/hf_home
# Models and data are local files. ONLINE=1 (prereg_garg: training and the old
# harness stream WMT19 from the Hub) lifts this for that job only.
if [ "${ONLINE:-0}" = 1 ]; then
  export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0
else
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
fi
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$PROJECT_ROOT/code/phase3
export PROTECT_USERS="${PROTECT_USERS-STUDENT-ACCOUNT}"
export ORCH_HEADROOM_GB="${ORCH_HEADROOM_GB:-10}"
export ORCH_DYNAMIC=1
export GPUS="${GPUS_ALLOWED:-0 1 2 3 4 5 6}"          # never 7
export GPUS="${GPUS// /,}"
export ORCH_STATE="${ORCH_STATE:-orchestrator_state_v3.json}"
export ORCH_SENTINEL="${ORCH_SENTINEL:-_QUEUE_COMPLETE_V3}"
MANIFEST="${MANIFEST:?set MANIFEST}"
# REQUIRE: a file that must exist before anything runs. The 24 units need the
# gate's pass marker, whatever the scheduler does with their dependencies.
if [ -n "${REQUIRE:-}" ] && [ ! -f "$REQUIRE" ]; then
  echo "[v3] ABORT: $REQUIRE missing, the gate has not passed"; exit 4
fi
[ -f "$MANIFEST" ] || { echo "[v3] ABORT: no manifest $MANIFEST"; exit 2; }

nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv \
  | tee "logs/gpu_at_start_${PBS_JOBID:-none}.txt" || true
export ORCH_CELL_CLAIMS=1
echo "[$(date '+%F %T')] rdm_v3 job=${PBS_JOBID:-none} manifest=$MANIFEST shard=${ORCH_SHARD:-all} host=$(hostname)"
python -c "import torch,peft,transformers; print('[v3] torch',torch.__version__,'peft',peft.__version__,'tf',transformers.__version__)"
python -u code/phase3/scripts/orchestrator.py --manifest "$MANIFEST"
echo "[$(date '+%F %T')] orchestrator exited"
# POST_CHECK: a script whose exit status becomes the job's, so later jobs can wait
# on it with -W depend=afterok (the gate before the 24 units).
if [ -n "${POST_CHECK:-}" ]; then
  python "$POST_CHECK"; rc=$?
  echo "[v3] POST_CHECK $POST_CHECK exit $rc"
  exit $rc
fi
