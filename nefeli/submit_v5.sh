#!/bin/bash
# ============================================================
# submit_v5.sh — Rich Reward experiments
# ============================================================
# v5a: CNN-only + rich reward
# v5b: CNN+LSTM + rich reward  ← κλειδί: βοηθάει η μνήμη τώρα;
# v5c: CNN-only + BC warmstart + PPO fine-tune
# ============================================================

echo "=== Υποβολή v5 experiments ==="
echo ""
echo "  v5a: CNN-only + rich reward (crystals, scouts, workers)"
echo "  v5b: CNN+LSTM + rich reward (μνήμη vs χωρίς)"
echo "  v5c: BC warmstart + PPO fine-tune (AlphaGo approach)"
echo ""

JOB1=$(sbatch --parsable nefeli/job_cnn_v5a.slurm)
echo "v5a (CNN rich reward)     job ID: $JOB1"

JOB2=$(sbatch --parsable nefeli/job_lstm_v5b.slurm)
echo "v5b (LSTM rich reward)    job ID: $JOB2"

JOB3=$(sbatch --parsable nefeli/job_cnn_v5c.slurm)
echo "v5c (BC+PPO finetune)     job ID: $JOB3"

echo ""
echo "Παρακολούθηση:"
echo "  squeue -j $JOB1,$JOB2,$JOB3"
echo ""
echo "Live logs:"
echo "  tail -f logs/cnn_v5a_${JOB1}.out"
echo "  tail -f logs/lstm_v5b_${JOB2}.out"
echo "  tail -f logs/cnn_v5c_${JOB3}.out"
echo ""
echo "Αναμενόμενος χρόνος: ~7-9 ώρες"