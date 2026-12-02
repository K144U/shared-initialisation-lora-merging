#!/bin/bash
#PBS -N rdm_v3
#PBS -q gpu
#PBS -l select=1:ncpus=2:ngpus=1:mem=60gb
#PBS -l walltime=24:00:00
#PBS -j oe

# Launcher for notes/prereg_twosided_2026-12-02.md on sanjay.g, tree
# ~/projects/rdmerge_v3. The old ~/projects/rdmerge tree is only read (its conda
# env). Nothing on the student account is touched: PROTECT_USERS keeps our cells
# off any card that carries one of its processes.
#
#   qsub -v MANIFEST=code/phase3/configs/twosided_manifest.json,ORCH_STATE=ts0.json,ORCH_SHARD=0/4 \
#        -o ~/projects/rdmerge_v3/logs/pbs/ code/phase3/scripts/pbs_v3.sh
set -uo pipefail
export PROJECT_ROOT=$HOME/projects/rdmerge_v3
export RDMERGE_ROOT=$PROJECT_ROOT
cd "$PROJECT_ROOT" || exit 3
mkdir -p logs/pbs logs/orch

source /etc/profile 2>/dev/null
module load anaconda3/anaconda cuda12.2/toolkit/12.2.2 cudnn/9.14
source activate /home/sanjay.g/projects/rdmerge/.conda/envs/rdmerge
export PYTHONNOUSERSITE=1
export HF_HOME=$PROJECT_ROOT/cache/hf_home
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1        # models and data are local files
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
[ -f "$MANIFEST" ] || { echo "[v3] ABORT: no manifest $MANIFEST"; exit 2; }

nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv || true
echo "[$(date '+%F %T')] rdm_v3 job=${PBS_JOBID:-none} manifest=$MANIFEST shard=${ORCH_SHARD:-all} host=$(hostname)"
python -c "import torch,peft,transformers; print('[v3] torch',torch.__version__,'peft',peft.__version__,'tf',transformers.__version__)"
python -u code/phase3/scripts/orchestrator.py --manifest "$MANIFEST"
echo "[$(date '+%F %T')] orchestrator exited"
