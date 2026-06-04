#!/bin/bash
#SBATCH --job-name=maze_lstm_v5b
#SBATCH --output=/home/agterzis/maze_crawler/logs/lstm_v5b_%j.out
#SBATCH --error=/home/agterzis/maze_crawler/logs/lstm_v5b_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=a100
#SBATCH --time=09:00:00
# CNN+LSTM v5b: Rich reward — βοηθάει η μνήμη τώρα; 2M steps

source ~/miniconda/etc/profile.d/conda.sh
conda activate maze_rl
cd ~/maze_crawler
mkdir -p logs

echo "=========================================================="
echo "Starting job on $(hostname) at $(date)"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "Partition: $SLURM_JOB_PARTITION"
echo "=========================================================="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python training/train.py --config training/configs/cnn_lstm_v5b.yaml

echo "Job finished at $(date)."