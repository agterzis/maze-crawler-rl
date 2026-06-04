"""
plot_results.py
===============
Παράγει τα διαγράμματα για τη report:
  1. Learning curves Phase 2 (vs heuristic_v1) — final runs
  2. Evaluation comparison bar chart (stochastic + deterministic)
  3. Episode length comparison

Χρήση:
    python plot_results.py
"""

import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

LOG_DIR     = Path("log_from_nefeli")
RESULTS_DIR = Path("results")
OUT_DIR     = RESULTS_DIR

COLORS = {
    "CNN-only":          "#2196F3",
    "CNN + LSTM":        "#FF9800",
    "CNN + Transformer": "#4CAF50",
}

# ── Parsing ────────────────────────────────────────────────────────────────────

def parse_log(filepath):
    records = []
    pattern = re.compile(
        r"Step\s+([\d,]+)\s*\|\s*Episode\s+([\d,]+)\s*\|\s*WinRate\s+([\d.]+)\s*\|\s*Phase\s+(\d+)"
    )
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                step    = int(m.group(1).replace(",", ""))
                winrate = float(m.group(3))
                phase   = int(m.group(4))
                records.append((step, winrate, phase))
    return records


def smooth(values, window=30):
    if len(values) < window:
        return np.array(values, dtype=float)
    kernel = np.ones(window) / window
    padded = np.pad(values, (window // 2, window - window // 2 - 1), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


# ── 1. Learning curves — Phase 2 vs heuristic_v1 (final runs) ─────────────────

LOG_FILES_FINAL = {
    "CNN-only":          LOG_DIR / "cnn_only_17508.out",
    "CNN + LSTM":        LOG_DIR / "cnn_lstm_17509.out",
    "CNN + Transformer": LOG_DIR / "cnn_transformer_17510.out",
}

fig, ax = plt.subplots(figsize=(11, 5))

for name, log_path in LOG_FILES_FINAL.items():
    if not log_path.exists():
        print(f"  [skip] {log_path}")
        continue
    records = parse_log(log_path)
    ph2 = [(s, w) for (s, w, p) in records if p == 2]
    if not ph2:
        continue
    steps   = np.array([s for s, w in ph2]) / 1_000_000
    winrate = np.array([w for s, w in ph2])
    win_smooth = smooth(winrate, window=40)
    color = COLORS[name]
    ax.plot(steps, winrate, alpha=0.12, color=color, linewidth=0.7)
    ax.plot(steps, win_smooth, color=color, linewidth=2.2, label=name)

ax.set_xlabel("Training Steps (millions)", fontsize=12)
ax.set_ylabel("Win Rate vs heuristic_v1", fontsize=12)
ax.set_title("Learning Curves — Phase 2 vs heuristic_v1\n"
             "Curriculum: idle → heuristic_v2 → heuristic_v1 (1M steps each)",
             fontsize=13)
ax.legend(fontsize=11)
ax.set_ylim(-0.02, 0.55)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
ax.grid(True, alpha=0.3)
plt.tight_layout()
out = OUT_DIR / "learning_curves_final.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")


# ── 2. Evaluation bar chart (stochastic, final checkpoints) ───────────────────

eval_stochastic = {
    "CNN-only":          {"idle": 1.00, "heuristic_v1": 0.16, "heuristic_v2": 1.00, "random": 0.16},
    "CNN + LSTM":        {"idle": 0.98, "heuristic_v1": 0.04, "heuristic_v2": 1.00, "random": 0.10},
    "CNN + Transformer": {"idle": 1.00, "heuristic_v1": 0.02, "heuristic_v2": 0.98, "random": 0.10},
}
eval_stds = {
    "CNN-only":          {"idle": 0.00, "heuristic_v1": 0.37, "heuristic_v2": 0.00, "random": 0.37},
    "CNN + LSTM":        {"idle": 0.14, "heuristic_v1": 0.20, "heuristic_v2": 0.00, "random": 0.30},
    "CNN + Transformer": {"idle": 0.00, "heuristic_v1": 0.14, "heuristic_v2": 0.14, "random": 0.30},
}
ep_lens = {
    "CNN-only":          {"idle": 12, "heuristic_v1": 38, "heuristic_v2": 12, "random": 36},
    "CNN + LSTM":        {"idle": 12, "heuristic_v1": 31, "heuristic_v2": 12, "random": 33},
    "CNN + Transformer": {"idle": 12, "heuristic_v1": 35, "heuristic_v2": 12, "random": 33},
}

opponents  = ["idle", "heuristic_v1", "heuristic_v2", "random"]
opp_labels = ["vs Idle", "vs Heuristic-v1\n(pure racer)", "vs Heuristic-v2\n(scout builder)", "vs Random\n(Kaggle built-in)"]
model_names = list(eval_stochastic.keys())
x     = np.arange(len(opponents))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 5))
for i, (mname, color) in enumerate(COLORS.items()):
    wins = [eval_stochastic[mname][o] for o in opponents]
    stds = [eval_stds[mname][o] for o in opponents]
    offset = (i - 1) * width
    bars = ax.bar(x + offset, wins, width, label=mname,
                  color=color, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.errorbar(x + offset, wins, yerr=stds, fmt="none",
                ecolor="black", elinewidth=1.2, capsize=3)
    for j, opp in enumerate(opponents):
        elen = ep_lens[mname][opp]
        val  = wins[j]
        ax.text(x[j] + offset, val + 0.03, f"{elen}s",
                ha="center", va="bottom", fontsize=7.5, color="#333333")

ax.set_xlabel("Opponent", fontsize=12)
ax.set_ylabel("Win Rate (stochastic policy, 50 episodes)", fontsize=12)
ax.set_title("Final Evaluation: CNN-only vs CNN+LSTM vs CNN+Transformer\n"
             "(Stochastic policy, 50 episodes each, Curriculum v3 checkpoints)", fontsize=13)
ax.set_xticks(x)
ax.set_xticklabels(opp_labels, fontsize=11)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
ax.set_ylim(0, 1.20)
ax.legend(fontsize=11)
ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
out = OUT_DIR / "evaluation_final.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")


# ── 3. Phase 2 avg episode length comparison ──────────────────────────────────

# CNN-only: 996K / 24940 ep ≈ 39.9 | LSTM: 997K / 33950 ep ≈ 29.4 | Transformer: 995K / 30900 ep ≈ 32.2
ep_len_ph2 = {
    "CNN-only":          39.9,
    "CNN + LSTM":        29.4,
    "CNN + Transformer": 32.2,
}

fig, ax = plt.subplots(figsize=(9, 3.5))
bar_labels = list(ep_len_ph2.keys())
bar_values = list(ep_len_ph2.values())
bar_colors = [COLORS[k] for k in bar_labels]
bars = ax.barh(bar_labels, bar_values, color=bar_colors, alpha=0.85, edgecolor="white")
for bar, val in zip(bars, bar_values):
    ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f} steps/ep", va="center", fontsize=11)
ax.set_xlabel("Average Episode Length in Phase 2 (steps)", fontsize=12)
ax.set_title("Average Episode Length vs heuristic_v1 (Phase 2)\n"
             "CNN-only survives longest → more opportunities to win", fontsize=12)
ax.set_xlim(0, 55)
ax.grid(True, axis="x", alpha=0.3)
plt.tight_layout()
out = OUT_DIR / "episode_length_final.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")


# ── 4. Summary table: all experiments across runs ─────────────────────────────

fig, ax = plt.subplots(figsize=(13, 4))
ax.axis("off")

columns = ["Run", "Μοντέλο", "Curriculum", "Steps", "Peak WinRate\nvs h_v1 (train)", "Eval WinRate\nvs h_v1 (stoch)"]
rows = [
    ["17274/275", "CNN / LSTM", "idle→h_v1→...", "500K/1M", "0.26 / 0.10", "10% / 6%"],
    ["17306/307", "CNN / LSTM", "idle→h_v1→... (fixed PPO)", "500K/1M", "0.26 / 0.08", "—"],
    ["17327/328/329", "CNN/LSTM/Transf.", "idle→h_v1→... (obs fix)", "500K/1M/1M", "0.26/0.10/0.22", "10%/6%/2%"],
    ["17386/387/388", "CNN/LSTM/Transf.", "v2: idle→h_v2→random→h_v1", "500K/1M/1M", "0.34/0.22/0.22", "12%/8%/6%"],
    ["17508/509/510", "CNN/LSTM/Transf.", "v3: idle→h_v2→h_v1 ✓", "1M/1M/1M", "0.30/0.20/0.28", "16%/4%/2%"],
]

table = ax.table(cellText=rows, colLabels=columns, cellLoc="center", loc="center")
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.8)

# Header styling
for j in range(len(columns)):
    table[0, j].set_facecolor("#1565C0")
    table[0, j].set_text_props(color="white", fontweight="bold")

# Last row highlight (best run)
for j in range(len(columns)):
    table[5, j].set_facecolor("#E3F2FD")

ax.set_title("Ιστορικό Experiments — Maze Crawler RL", fontsize=13, pad=15, fontweight="bold")
plt.tight_layout()
out = OUT_DIR / "experiments_summary.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")

print("\nΌλα τα διαγράμματα έτοιμα.")