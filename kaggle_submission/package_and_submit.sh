#!/bin/bash
# ============================================================
# package_and_submit.sh
# ============================================================
# Φτιάχνει το submission.tar.gz και το υποβάλλει στο Kaggle.
#
# Χρήση:
#   bash kaggle_submission/package_and_submit.sh
#
# Απαιτεί:
#   - kaggle CLI: pip install kaggle
#   - ~/.kaggle/kaggle.json με τα credentials σου
# ============================================================

set -e  # σταμάτα αν κάτι αποτύχει

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="$SCRIPT_DIR/build"

echo "=== Maze Crawler Submission Packager ==="
echo ""

# ── 1. Καθαρισμός παλιών files ────────────────────────────────────────────────
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

# ── 2. Αντιγραφή αρχείων ──────────────────────────────────────────────────────
echo "Copying files..."

# Το κύριο submission script
cp "$SCRIPT_DIR/submission.py"   "$BUILD_DIR/submission.py"

# Model weights — χρησιμοποιεί τον καλύτερο CNN-only agent
cp "$PROJECT_DIR/results/final_cnn_only.pt"  "$BUILD_DIR/weights.pt"
echo "  ✓ weights.pt (final_cnn_only.pt)"

# Model code
cp -r "$PROJECT_DIR/models"  "$BUILD_DIR/models"
echo "  ✓ models/"

# Environment code
cp -r "$PROJECT_DIR/env"     "$BUILD_DIR/env"
echo "  ✓ env/"

# ── 3. Καθαρισμός Python cache ────────────────────────────────────────────────
find "$BUILD_DIR" -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find "$BUILD_DIR" -name "*.pyc"       -delete              2>/dev/null || true

# ── 4. Δημιουργία tar.gz ──────────────────────────────────────────────────────
OUTPUT="$SCRIPT_DIR/submission.tar.gz"
cd "$BUILD_DIR"
tar -czf "$OUTPUT" .
cd "$PROJECT_DIR"

SIZE=$(du -sh "$OUTPUT" | cut -f1)
echo ""
echo "Created: $OUTPUT ($SIZE)"
echo ""

# ── 5. Τοπικό test πριν το submit (προαιρετικό) ───────────────────────────────
echo "=== Quick local test ==="
python - << 'PYEOF'
import sys
sys.path.insert(0, "kaggle_submission/build")
from submission import agent
print("  Import OK — agent function loaded successfully")
PYEOF

echo ""

# ── 6. Υποβολή στο Kaggle ─────────────────────────────────────────────────────
COMPETITION="maze-crawler"   # ← αλλάξτε αν το όνομα είναι διαφορετικό
MESSAGE="CNN-only PPO agent, curriculum v3, 2M steps"

echo "=== Submitting to Kaggle ==="
echo "Competition: $COMPETITION"
echo "Message:     $MESSAGE"
echo ""

# Έλεγχος αν είναι εγκατεστημένο το kaggle CLI
if ! command -v kaggle &> /dev/null; then
    echo "ERROR: kaggle CLI not found. Install with: pip install kaggle"
    echo ""
    echo "Manual submit:"
    echo "  kaggle competitions submit -c $COMPETITION -f $OUTPUT -m \"$MESSAGE\""
    exit 1
fi

kaggle competitions submit \
    -c "$COMPETITION" \
    -f "$OUTPUT" \
    -m "$MESSAGE"

echo ""
echo "=== Done! ==="
echo "Check results: https://www.kaggle.com/competitions/$COMPETITION/submissions"