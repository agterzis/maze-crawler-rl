#!/bin/bash
# ============================================================
# nefeli/setup_nefeli.sh
# ============================================================
# Εγκατάσταση project στο Nefeli cluster.
#
# Τρέξε ΜΙΑ ΦΟΡΑ από το login node:
#   bash nefeli/setup_nefeli.sh
# ============================================================

set -e

echo "=== Nefeli Setup: Maze Crawler ==="
echo "Node: $(hostname)"
echo "Date: $(date)"
echo ""

# ── Ελέγξτε ποια CUDA version υποστηρίζει το σύστημα ─────────
echo "Driver / CUDA info:"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo "(nvidia-smi δεν τρέχει στο login node — κανονικό)"
# Αν δείτε "CUDA Version: 12.x" στο nvidia-smi, χρησιμοποιήστε cu121 παρακάτω.
# Αν δείτε "11.8", χρησιμοποιήστε cu118.

# ── Conda environment ──────────────────────────────────────────
source ~/miniconda/etc/profile.d/conda.sh

ENV_NAME="maze_rl"

if conda env list | grep -q "^${ENV_NAME}"; then
    echo "Conda env '${ENV_NAME}' υπάρχει ήδη — skip δημιουργίας."
else
    echo "Δημιουργία conda env '${ENV_NAME}' με Python 3.10..."
    conda create -n "$ENV_NAME" python=3.10 -y
fi

conda activate "$ENV_NAME"
echo "Conda env: $CONDA_DEFAULT_ENV"

# ── PyTorch με CUDA ────────────────────────────────────────────
# Ελέγξτε CUDA version: nvidia-smi (σε GPU node) ή /usr/local/cuda/version.txt
# Nefeli με driver ~525+ υποστηρίζει CUDA 12.x
#
# Αν CUDA 12.x:  pip install torch --index-url https://download.pytorch.org/whl/cu121
# Αν CUDA 11.8:  pip install torch --index-url https://download.pytorch.org/whl/cu118
#
# Ξεκινάμε με cu121 (πιο πιθανό για νέο cluster):
pip install torch --index-url https://download.pytorch.org/whl/cu121 --quiet

# ── Υπόλοιπα dependencies ──────────────────────────────────────
pip install \
    kaggle-environments \
    numpy scipy \
    matplotlib seaborn \
    jupyter ipykernel ipywidgets \
    tensorboard \
    pyyaml tqdm pandas \
    --quiet

# ── Επαλήθευση PyTorch + CUDA ──────────────────────────────────
echo ""
python -c "
import torch
print(f'PyTorch:        {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU:            {torch.cuda.get_device_name(0)}')
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f'VRAM:           {vram:.1f} GB')
else:
    print('(CUDA δεν φαίνεται — κανονικό αν τρέχουμε στο login node)')
"

echo ""
echo "=== Setup complete! ==="
echo ""
echo "Επόμενο βήμα — υποβολή και των τριών experiments:"
echo "  bash nefeli/submit_all.sh"