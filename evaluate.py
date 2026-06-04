"""
evaluate.py
===========
Αξιολόγηση trained checkpoints σε αγώνες vs διάφορους αντιπάλους.

Χρήση:
    python evaluate.py --checkpoints results/final_cnn_only.pt results/final_cnn_lstm.pt
    python evaluate.py --checkpoints results/final_cnn_only.pt --opponents idle heuristic_v1 heuristic_v2
    python evaluate.py --checkpoints results/final_cnn_only.pt --n_episodes 100 --deterministic

Έξοδος:
    Πίνακας σύγκρισης: WinRate / AvgEpisodeLength / AvgReward για κάθε (model, opponent).
"""

import argparse
import random
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from kaggle_environments import make

sys.path.insert(0, str(Path(__file__).parent))

from env.observation import obs_to_tensor, N_CHANNELS, N_SCALARS
from env.helpers     import my_factory, FACTORY, SCOUT, WORKER, MINER
from models.policy   import build_policy, ACTIONS_BY_TYPE
from torch.distributions import Categorical


# ══════════════════════════════════════════════════════════════════════════════
# Opponents (ίδιοι με train.py)
# ══════════════════════════════════════════════════════════════════════════════

def make_idle():
    def agent(obs, config):
        return {uid: "IDLE" for uid, d in obs.robots.items() if d[4] == obs.player}
    return agent


def make_heuristic_v1():
    from env.helpers import has_road
    def agent(obs, config):
        actions = {}
        for uid, data in obs.robots.items():
            if data[4] != obs.player:
                continue
            rtype, col, row = data[0], data[1], data[2]
            jump_cd = data[6] if len(data) > 6 else 0
            if rtype == FACTORY:
                if has_road(obs, config, col, row, "NORTH"):
                    actions[uid] = "NORTH"
                elif jump_cd == 0:
                    actions[uid] = "JUMP_NORTH"
                elif has_road(obs, config, col, row, "EAST"):
                    actions[uid] = "EAST"
                elif has_road(obs, config, col, row, "WEST"):
                    actions[uid] = "WEST"
                else:
                    actions[uid] = "IDLE"
            else:
                actions[uid] = "NORTH"
        return actions
    return agent


def make_heuristic_v2():
    from env.helpers import has_road, nearest_crystal, neighbor
    _tabu = {}
    def agent(obs, config):
        actions = {}
        rbots = {uid: d for uid, d in obs.robots.items() if d[4] == obs.player}
        f_uid, f_data = my_factory(obs)
        scout_count = sum(1 for d in rbots.values() if d[0] == SCOUT)
        for uid, data in rbots.items():
            rtype, col, row, energy = data[0], data[1], data[2], data[3]
            jump_cd  = data[6] if len(data) > 6 else 0
            build_cd = data[7] if len(data) > 7 else 0
            if rtype == FACTORY:
                if scout_count == 0 and build_cd == 0 and energy >= config.scoutCost:
                    actions[uid] = "BUILD_SCOUT"
                elif has_road(obs, config, col, row, "NORTH"):
                    actions[uid] = "NORTH"
                elif jump_cd == 0:
                    actions[uid] = "JUMP_NORTH"
                elif has_road(obs, config, col, row, "EAST"):
                    actions[uid] = "EAST"
                elif has_road(obs, config, col, row, "WEST"):
                    actions[uid] = "WEST"
                else:
                    actions[uid] = "IDLE"
            elif rtype == SCOUT:
                crystal = nearest_crystal(obs, config, col, row, _tabu)
                if crystal:
                    cx, cy = crystal
                    nb = neighbor(col, row, cx, cy)
                    actions[uid] = nb if nb else "IDLE"
                else:
                    actions[uid] = "NORTH"
            else:
                actions[uid] = "NORTH"
        return actions
    return agent


OPPONENT_REGISTRY = {
    "idle":         make_idle,
    "random":       "random",          # Kaggle built-in
    "heuristic_v1": make_heuristic_v1,
    "heuristic_v2": make_heuristic_v2,
}


# ══════════════════════════════════════════════════════════════════════════════
# Φόρτωση checkpoint
# ══════════════════════════════════════════════════════════════════════════════

def load_policy(checkpoint_path: str, device: torch.device):
    """Φορτώνει checkpoint και επιστρέφει (policy, cfg, name)."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg  = ckpt["cfg"]

    policy = build_policy(
        encoder_size = cfg.get("encoder_size", "medium"),
        memory_type  = cfg.get("memory_type",  "lstm"),
        feature_dim  = cfg.get("feature_dim",  256),
        hidden_dim   = cfg.get("hidden_dim",   256),
        in_channels  = N_CHANNELS,
        n_scalars    = N_SCALARS,
    )
    policy.load_state_dict(ckpt["policy_state"])
    policy.to(device)
    policy.eval()

    name = cfg.get("run_name", Path(checkpoint_path).stem)
    step = ckpt.get("global_step", 0)
    return policy, cfg, f"{name} (step {step:,})"


# ══════════════════════════════════════════════════════════════════════════════
# Ένα episode
# ══════════════════════════════════════════════════════════════════════════════

def run_episode(
    policy,
    opponent,
    device: torch.device,
    deterministic: bool = True,
    seed: Optional[int] = None,
) -> dict:
    """
    Τρέχει ένα episode και επιστρέφει στατιστικά.

    Returns:
        dict με: won (bool), episode_length (int), total_reward (float),
                 reward_env_final (float)
    """
    seed = seed if seed is not None else random.randint(0, 100_000)
    env     = make("crawl", configuration={"randomSeed": seed})
    trainer = env.train([None, opponent])
    obs     = trainer.reset()

    hidden    = policy.init_hidden(1, device)
    ep_steps  = 0
    total_rew = 0.0

    while True:
        grid, scalars = obs_to_tensor(obs, env.configuration, ep_steps)
        grid    = grid.to(device)
        scalars = scalars.to(device)

        robots_own = {uid: d for uid, d in obs.robots.items() if d[4] == obs.player}
        actions_env = {}

        if robots_own:
            g = grid.unsqueeze(0).unsqueeze(0)
            s = scalars.unsqueeze(0).unsqueeze(0)
            hidden_step = hidden

            with torch.no_grad():
                for uid, data in robots_own.items():
                    rtype = data[0]
                    logits, _, h_new = policy(g, [rtype], hidden_step, s)
                    logit = logits[rtype].squeeze()

                    if deterministic:
                        a_idx = logit.argmax().item()
                    else:
                        a_idx = Categorical(logits=logit).sample().item()

                    actions_env[uid] = ACTIONS_BY_TYPE[rtype][a_idx]

                    if rtype == FACTORY:
                        hidden = h_new

        obs_new, reward_env, done, _ = trainer.step(actions_env)
        ep_steps  += 1
        total_rew += float(reward_env)
        obs        = obs_new

        if done:
            won = reward_env > -100
            return {
                "won":           won,
                "episode_length": ep_steps,
                "total_reward":  total_rew,
                "reward_env_final": float(reward_env),
            }


# ══════════════════════════════════════════════════════════════════════════════
# Αξιολόγηση: N episodes vs ένας opponent
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(
    policy,
    opponent_name: str,
    n_episodes: int,
    device: torch.device,
    deterministic: bool = True,
) -> dict:
    """Τρέχει N episodes και επιστρέφει συγκεντρωτικά στατιστικά."""
    opp_factory = OPPONENT_REGISTRY[opponent_name]
    opponent    = opp_factory() if callable(opp_factory) else opp_factory

    wins, lengths, rewards = [], [], []

    for i in range(n_episodes):
        result = run_episode(policy, opponent, device, deterministic, seed=i)
        wins.append(float(result["won"]))
        lengths.append(result["episode_length"])
        rewards.append(result["total_reward"])

    return {
        "win_rate":       np.mean(wins),
        "win_std":        np.std(wins),
        "avg_length":     np.mean(lengths),
        "std_length":     np.std(lengths),
        "avg_reward":     np.mean(rewards),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Evaluate trained Maze Crawler agents")
    parser.add_argument("--checkpoints", nargs="+", required=True,
                        help="Paths to .pt checkpoint files")
    parser.add_argument("--opponents", nargs="+",
                        default=["idle", "heuristic_v1", "heuristic_v2", "random"],
                        help="Opponents to evaluate against")
    parser.add_argument("--n_episodes", type=int, default=50,
                        help="Episodes per (model, opponent) pair")
    parser.add_argument("--deterministic", action="store_true",
                        help="Use greedy (argmax) action selection instead of sampling")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)

    # Φόρτωση models
    models = []
    for ckpt_path in args.checkpoints:
        policy, cfg, name = load_policy(ckpt_path, device)
        models.append((name, policy))
        print(f"Loaded: {name}")
    print()

    action = "deterministic (argmax)" if args.deterministic else "stochastic (sample)"
    print(f"Evaluating {args.n_episodes} episodes per pair | Action: {action}\n")

    # Header
    col_w = 14
    opp_names = args.opponents
    header = f"{'Model':<45}" + "".join(f"{'vs ' + o:>{col_w}}" for o in opp_names)
    print(header)
    print("─" * len(header))

    # Αξιολόγηση
    all_results = {}
    for model_name, policy in models:
        row = f"{model_name:<45}"
        all_results[model_name] = {}
        for opp in opp_names:
            stats = evaluate(policy, opp, args.n_episodes, device, args.deterministic)
            wr  = stats["win_rate"]
            avg = stats["avg_length"]
            cell = f"{wr:.0%}({avg:.0f})"   # π.χ. "24%(41)"
            row += f"{cell:>{col_w}}"
            all_results[model_name][opp] = stats
        print(row)

    print()
    print("Format: WinRate%(AvgEpLength)")
    print()

    # Αναλυτικός πίνακας
    print("─" * 60)
    print("Detailed results:")
    print("─" * 60)
    for model_name, results in all_results.items():
        print(f"\n{model_name}")
        for opp, stats in results.items():
            print(f"  vs {opp:<14}  WinRate={stats['win_rate']:.1%} ±{stats['win_std']:.2f}"
                  f"  AvgLen={stats['avg_length']:.1f}±{stats['std_length']:.1f}"
                  f"  AvgRew={stats['avg_reward']:.1f}")


if __name__ == "__main__":
    main()