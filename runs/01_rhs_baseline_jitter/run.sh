#!/bin/bash
#SBATCH --job-name=01_rhs_baseline_jitter_gradp
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8192
#SBATCH --gres=gpu:1
#SBATCH --time=00:01:00
#SBATCH --output=out/%x.out
#SBATCH --error=out/%x.err

cd "$SLURM_SUBMIT_DIR"
mkdir -p out

echo "Host: $HOSTNAME"
nvidia-smi
echo "Monitoring GPU"
nvidia-smi --query-gpu=timestamp,name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory --format=csv -lms 200 > out/${SLURM_JOB_NAME}.gpu.log & GPU_MON_PID=$!

echo "Loading modules"
module load devel/cuda/12.6
module load lib/hdf5/1.12-gnu-11.4

echo "Running simulation"
./miluphcuda -A -c out/conserved_quantities_jitter_gradp.log -f data/gradp.0000 -g -H -I rk2_adaptive -m ./material-config/material.cfg -n 0

kill $GPU_MON_PID