#!/bin/bash
#SBATCH --job-name=01_rhs_baseline_no_jitter
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16384
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --output=out/%x.out
#SBATCH --error=out/%x.err

cd "$SLURM_SUBMIT_DIR"
mkdir -p out

echo "Host: $HOSTNAME"
nvidia-smi

echo "Loading modules"
module load devel/cuda/12.6
module load lib/hdf5/1.12-gnu-11.4

nvidia-smi --query-gpu=timestamp,name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory --format=csv -l 2 > out/${SLURM_JOB_NAME}.gpu.log & GPU_MON_PID=$!

./miluphcuda -A -c out/conserved_quantities.log -f data/divp.0000 -g -H -I rk2_adaptive -m ./material-config/material.cfg -n 0
