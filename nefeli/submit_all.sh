#!/bin/bash
# ============================================================
# nefeli/submit_all.sh
# ============================================================
# Υποβάλλει και τα τρία experiments ταυτόχρονα στο Nefeli.
# Τρέχουν παράλληλα (διαφορετικά GPUs / nodes).
#
# Χρήση: bash nefeli/submit_all.sh
# ============================================================

echo "=== Υποβολή experiments ==="

JOB1=$(sbatch --parsable nefeli/job_cnn.slurm)
echo "CNN-only      job ID: $JOB1"

JOB2=$(sbatch --parsable nefeli/job_lstm.slurm)
echo "CNN+LSTM      job ID: $JOB2"

JOB3=$(sbatch --parsable nefeli/job_transformer.slurm)
echo "CNN+Transf.   job ID: $JOB3"

echo ""
echo "Παρακολούθηση:"
echo "  squeue -j $JOB1,$JOB2,$JOB3"
echo ""
echo "Logs:"
echo "  tail -f logs/cnn_only_${JOB1}.out"
echo "  tail -f logs/cnn_lstm_${JOB2}.out"
echo "  tail -f logs/cnn_transformer_${JOB3}.out"
echo ""
echo "TensorBoard (αφού τελειώσουν):"
echo "  tensorboard --logdir results/"