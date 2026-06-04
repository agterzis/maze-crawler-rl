"""
build_standalone.py
===================
Δημιουργεί ένα self-contained submission.py που περιέχει:
  - Όλο τον model code (encoder, memory, policy, observation, helpers)
  - Τα model weights ενσωματωμένα ως base64 string
  - Την agent() function για το Kaggle

Χρήση:
    python kaggle_submission/build_standalone.py

Έξοδος:
    kaggle_submission/submission_standalone.py  ← αυτό ανεβάζουμε στο Kaggle
"""

import base64
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent  # maze_crawler/

WEIGHTS_PATH = ROOT / "results" / "final_cnn_only.pt"
OUTPUT_PATH  = Path(__file__).parent / "submission_standalone.py"

# ── Αρχεία που θα ενσωματωθούν ───────────────────────────────────────────────

CODE_FILES = [
    ("env/helpers.py",     ROOT / "env/helpers.py"),
    ("env/observation.py", ROOT / "env/observation.py"),
    ("models/encoder.py",  ROOT / "models/encoder.py"),
    ("models/memory.py",   ROOT / "models/memory.py"),
    ("models/policy.py",   ROOT / "models/policy.py"),
]

# ── Φόρτωση weights ───────────────────────────────────────────────────────────

print(f"Loading weights from {WEIGHTS_PATH}...")
weights_bytes  = WEIGHTS_PATH.read_bytes()
weights_b64    = base64.b64encode(weights_bytes).decode("ascii")
weights_mb     = len(weights_bytes) / 1_000_000
print(f"  Size: {weights_mb:.1f} MB → {len(weights_b64)/1000:.0f} KB base64")

# ── Φόρτωση code ──────────────────────────────────────────────────────────────

code_sections = {}
for name, path in CODE_FILES:
    code_sections[name] = path.read_text(encoding="utf-8")
    print(f"  Included: {name} ({path.stat().st_size} bytes)")

# ── Δημιουργία standalone submission ─────────────────────────────────────────

lines = []
lines.append('"""')
lines.append("Maze Crawler RL Agent — self-contained submission")
lines.append("CNN-only PPO, curriculum v3, 2M steps")
lines.append('"""')
lines.append("")
lines.append("# ═══════════════════════════════════════════════════════════")
lines.append("# AUTO-GENERATED — do not edit manually")
lines.append("# Built by kaggle_submission/build_standalone.py")
lines.append("# ═══════════════════════════════════════════════════════════")
lines.append("")
lines.append("import os, sys, io, base64, math")
lines.append("import numpy as np")
lines.append("import torch")
lines.append("import torch.nn as nn")
lines.append("import torch.nn.functional as F")
lines.append("from torch.distributions import Categorical")
lines.append("")

# Ενσωμάτωση weights ως base64
lines.append("# ── Model Weights (base64-encoded) ──────────────────────────")
lines.append(f"_WEIGHTS_B64 = (")
# Split σε γραμμές των 120 χαρακτήρων
chunk_size = 120
for i in range(0, len(weights_b64), chunk_size):
    chunk = weights_b64[i:i+chunk_size]
    lines.append(f'    "{chunk}"')
lines.append(")")
lines.append("")

# Ενσωμάτωση code modules (με αφαίρεση cross-module imports)
# Όλα βρίσκονται πλέον στο ίδιο namespace — τα inter-module imports σπάνε
STRIP_PREFIXES = (
    "from models.",
    "from env.",
    "import os",
    "import sys",
    "import math",
    "import numpy",
    "import torch",
    "from torch",
)

for name, code in code_sections.items():
    lines.append(f"# ── {name} ──────────────────────────────────────────────────────────")
    for line in code.split("\n"):
        stripped = line.strip()
        if any(stripped.startswith(p) for p in STRIP_PREFIXES):
            lines.append(f"# [removed import] {line}")
        else:
            lines.append(line)
    lines.append("")

# Agent function
lines.append("""
# ── Global state ───────────────────────────────────────────────────────────────

_policy      = None
_hidden      = None
_device      = torch.device("cpu")
_last_step   = -1


def _load_policy():
    global _policy, _hidden
    weights_bytes = base64.b64decode("".join(_WEIGHTS_B64.split()))
    buf  = io.BytesIO(weights_bytes)
    ckpt = torch.load(buf, map_location=_device, weights_only=False)
    cfg  = ckpt["cfg"]
    _policy = build_policy(
        encoder_size = cfg.get("encoder_size", "medium"),
        memory_type  = cfg.get("memory_type",  "none"),
        feature_dim  = cfg.get("feature_dim",  256),
        hidden_dim   = cfg.get("hidden_dim",   256),
        in_channels  = N_CHANNELS,
        n_scalars    = N_SCALARS,
    )
    _policy.load_state_dict(ckpt["policy_state"])
    _policy.to(_device)
    _policy.eval()
    _hidden = _policy.init_hidden(1, _device)


def agent(obs, config):
    global _policy, _hidden, _last_step

    if _policy is None:
        _load_policy()

    current_step = getattr(obs, "step", 0)
    if current_step <= _last_step:
        _hidden = _policy.init_hidden(1, _device)
    _last_step = current_step

    grid, scalars = obs_to_tensor(obs, config, current_step)
    g = grid.to(_device).unsqueeze(0).unsqueeze(0)
    s = scalars.to(_device).unsqueeze(0).unsqueeze(0)

    robots_own = {uid: d for uid, d in obs.robots.items() if d[4] == obs.player}
    actions = {}
    if not robots_own:
        return actions

    with torch.no_grad():
        for uid, data in robots_own.items():
            rtype = data[0]
            logits, _, h_new = _policy(g, [rtype], _hidden, s)
            logit = logits[rtype].squeeze()
            a_idx = logit.argmax().item()
            actions[uid] = ACTIONS_BY_TYPE[rtype][a_idx]
            if rtype == 0:
                _hidden = h_new

    return actions
""")

# ── Γράψιμο αρχείου ───────────────────────────────────────────────────────────

output_text = "\n".join(lines)
OUTPUT_PATH.write_text(output_text, encoding="utf-8")

size_kb = OUTPUT_PATH.stat().st_size / 1000
print(f"\nCreated: {OUTPUT_PATH}")
print(f"Size: {size_kb:.0f} KB")
print("\nNext step:")
print(f"  kaggle competitions submit -c maze-crawler -f {OUTPUT_PATH} -m 'CNN-only PPO agent'")