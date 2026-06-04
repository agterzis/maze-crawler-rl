"""
make_rich_observation.py
========================
Βρίσκει ένα "πλούσιο" observation (όσα περισσότερα channels ενεργά γίνεται)
και παράγει: (1) εικόνα 15 channels, (2) το raw obs object για τη διαφάνεια.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib.pyplot as plt
from kaggle_environments import make
from env.observation import obs_to_tensor, CHANNEL_NAMES, N_CHANNELS
from env.helpers import has_road, my_factory, my_robots, nearest_crystal
from env.helpers import FACTORY, SCOUT, WORKER, MINER
from training.tournament_advanced import make_helpers, factory_bfs_move


def dir_toward(col, row, tx, ty):
    """Κατεύθυνση (string) προς τον στόχο (col,row)→(tx,ty)."""
    if ty > row: return "NORTH"
    if ty < row: return "SOUTH"
    if tx > col: return "EAST"
    if tx < col: return "WEST"
    return "NORTH"


# ── "Rich" agent: BFS επιβίωση + χτίζει όλους τους τύπους ──────────────────────
def rich_agent(obs, config):
    actions = {}
    helpers = make_helpers(obs, config)
    rbots = helpers[4]
    f_data = next((d for d in rbots.values() if d[0] == FACTORY), None)
    if f_data is None:
        return actions
    reserved = set()
    counts = {rt: sum(1 for d in rbots.values() if d[0] == rt) for rt in range(4)}
    nodes = {tuple(map(int, k.split(","))) for k in obs.miningNodes}

    for uid, data in rbots.items():
        rt, col, row, energy = data[0], data[1], data[2], data[3]
        bcd = data[7] if len(data) > 7 else 0
        gap = row - obs.southBound

        if rt == FACTORY:
            # Χτίσε μόνο όταν είμαστε ασφαλείς (gap μεγάλο)
            if gap >= 4 and bcd == 0:
                if counts[SCOUT] == 0 and energy >= config.scoutCost + 100:
                    actions[uid] = "BUILD_SCOUT"; counts[SCOUT] += 1; continue
                if counts[WORKER] == 0 and energy >= config.workerCost + 100:
                    actions[uid] = "BUILD_WORKER"; counts[WORKER] += 1; continue
                if counts[MINER] == 0 and energy >= config.minerCost + 100:
                    actions[uid] = "BUILD_MINER"; counts[MINER] += 1; continue
            act, res = factory_bfs_move(uid, data, obs, config, reserved, helpers)
            actions[uid] = act
            if res: reserved.add(res)

        elif rt == SCOUT:
            crystal = nearest_crystal(obs, col, row)
            actions[uid] = dir_toward(col, row, crystal[0], crystal[1]) if crystal else "NORTH"

        elif rt == MINER:
            if (col, row) in nodes:
                actions[uid] = "TRANSFORM"
            elif nodes:
                tgt = min(nodes, key=lambda n: abs(n[0]-col)+abs(n[1]-row))
                actions[uid] = dir_toward(col, row, tgt[0], tgt[1])
            else:
                actions[uid] = "NORTH"

        elif rt == WORKER:
            actions[uid] = "NORTH"

    return actions


# ── Τρέξε παιχνίδια & βρες το πιο "γεμάτο" observation ─────────────────────────
def richness_score(grid):
    """Πόσα channels είναι ενεργά, με βάρος στα σπάνια (enemy, mines, nodes)."""
    weights = {9: 4, 11: 5, 12: 5, 13: 3, 6: 2, 7: 2, 8: 2, 10: 1}
    score = 0
    for ch in range(N_CHANNELS):
        nz = (grid[ch] > 0).sum().item()
        if nz > 0:
            score += weights.get(ch, 1)
    return score

best = {"score": -1, "obs": None, "config": None, "step": 0}

for seed in range(40):
    env = make("crawl", configuration={"randomSeed": seed})
    trainer = env.train([None, "random"])
    obs = trainer.reset()
    step = 0
    while True:
        grid, _ = obs_to_tensor(obs, env.configuration, step)
        sc = richness_score(grid)
        if sc > best["score"]:
            best.update(score=sc, obs=obs, config=env.configuration, step=step)
        acts = rich_agent(obs, env.configuration)
        obs, _, done, _ = trainer.step(acts)
        step += 1
        if done:
            break

obs, config, step = best["obs"], best["config"], best["step"]
grid, scalars = obs_to_tensor(obs, config, step)
print(f"Best richness score: {best['score']} at step {step}")

# Ποια channels ενεργά
active = [(i, CHANNEL_NAMES[i], int((grid[i] > 0).sum()))
          for i in range(N_CHANNELS) if (grid[i] > 0).sum() > 0]
print(f"Active channels: {len(active)}/{N_CHANNELS}")
for i, name, nz in active:
    print(f"  [{i:2d}] {name:<25} {nz}/400")

# ── Εικόνα 15 channels ────────────────────────────────────────────────────────
cmaps = (["Blues"]*4 + ["Greys"] + ["Greens"]*4 + ["Reds"]
         + ["YlOrBr", "Purples", "Purples", "Oranges", "RdYlGn"])
fig, axes = plt.subplots(3, 5, figsize=(18, 11))
axes = axes.flatten()
for i in range(N_CHANNELS):
    ax = axes[i]
    data = grid[i].numpy()
    im = ax.imshow(data, cmap=cmaps[i], origin="lower", vmin=0,
                   vmax=max(data.max(), 0.01), interpolation="nearest")
    nz = (data > 0).sum()
    ax.set_title(f"[{i}] {CHANNEL_NAMES[i]}", fontsize=10, pad=4)
    ax.set_xlabel(f"nonzero: {nz}/400", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.suptitle(f"Observation Tensor (15 x 20 x 20) — Step {step}  "
             f"({len(active)}/15 channels ενεργά)", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("results/observation_channels_rich.png", dpi=110, bbox_inches="tight")
plt.close()
print("\nSaved: results/observation_channels_rich.png")

# ── Raw obs object για τη διαφάνεια ───────────────────────────────────────────
print("\n" + "="*60)
print("  RAW OBS OBJECT (για τη διαφάνεια)")
print("="*60)
print(f"obs.player     = {obs.player}")
print(f"obs.southBound = {obs.southBound}")
print(f"obs.northBound = {obs.northBound}")
print(f"\nobs.robots = {{")
for uid, d in list(obs.robots.items())[:6]:
    tn = ["Factory","Scout","Worker","Miner"][d[0]]
    own = "δικό" if d[4]==obs.player else "εχθρ"
    print(f"    '{uid}': {list(d)},  # {tn} ({own})")
print(f"}}")
print(f"\nobs.crystals    = {dict(list(obs.crystals.items())[:4])}")
print(f"obs.miningNodes = {dict(list(obs.miningNodes.items())[:3])}")
print(f"obs.mines       = {dict(list(obs.mines.items())[:3])}")
print(f"obs.walls       = {list(obs.walls[:8])} ...  # 400 τιμές")