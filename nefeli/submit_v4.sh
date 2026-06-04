#!/bin/bash
# ============================================================
# nefeli/submit_v4.sh
# ============================================================
# Υποβάλλει τα 3 CNN-only ablation experiments (v4a/b/c).
# Τρέχουν παράλληλα — χρειάζονται 3 διαφορετικά GPUs/nodes.
#
# Χρήση: bash nefeli/submit_v4.sh
# ============================================================

echo "=== CNN-only Ablation v4 ==="
echo ""
echo "  v4a: Fix entropy collapse  (entropy_end=0.01)"
echo "  v4b: No entropy decay      (constant 0.015)"
echo "  v4c: Max reward signal     (north=0.10, jump=0.40, win=15)"
echo ""

JOB1=$(sbatch --parsable nefeli/job_cnn_v4a.slurm)
echo "v4a (entropy fix)   job ID: $JOB1"

JOB2=$(sbatch --parsable nefeli/job_cnn_v4b.slurm)
echo "v4b (no decay)      job ID: $JOB2"

JOB3=$(sbatch --parsable nefeli/job_cnn_v4c.slurm)
echo "v4c (max reward)    job ID: $JOB3"

echo ""
echo "Παρακολούθηση:"
echo "  squeue -j $JOB1,$JOB2,$JOB3"
echo "  squeue -u \$USER"
echo ""
echo "Live logs:"
echo "  tail -f logs/cnn_v4a_${JOB1}.out"
echo "  tail -f logs/cnn_v4b_${JOB2}.out"
echo "  tail -f logs/cnn_v4c_${JOB3}.out"
echo ""
echo "Αναμενόμενος χρόνος: ~7-8 ώρες (2M steps στο A100)"