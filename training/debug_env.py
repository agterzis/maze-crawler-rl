"""
training/debug_env.py
=====================
Diagnostic script: τρέχει μερικά episodes και εκτυπώνει ακριβώς
τι επιστρέφει το Maze Crawler environment.

Σκοπός: να καταλάβουμε γιατί WinRate = 0.00 σε ολόκληρο το training.

Ερωτήματα:
  1. Τι τιμές παίρνει το reward_env; (ποτέ > 0;)
  2. Πόσο κρατούν τα episodes; (γιατί ~43 steps;)
  3. Τι ακριβώς σκοτώνει τον agent; (scroll; εχθρός;)
  4. Τι κάνει ο "random" αντίπαλος;

Χρήση:
  python training/debug_env.py
"""

import sys
import random
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from kaggle_environments import make
from env.helpers import my_factory, FACTORY, SCOUT, WORKER, MINER

# ── Βοηθητική: όνομα τύπου robot ─────────────────────────────────────────────

RTYPE_NAMES = {FACTORY: "FACTORY", SCOUT: "SCOUT", WORKER: "WORKER", MINER: "MINER"}

# ── Στατιστικά ────────────────────────────────────────────────────────────────

def run_diagnostic(n_episodes: int = 20, agent_type: str = "random"):
    """
    Τρέχει n_episodes episodes με έναν agent_type vs random.

    agent_type:
      "random"    → και οι δύο random (baseline)
      "idle"      → ο agent μας κάνει πάντα IDLE (worst case)
      "north"     → ο agent μας κινείται πάντα βόρεια (best heuristic)
    """

    print(f"\n{'='*60}")
    print(f" DIAGNOSTIC: {agent_type} vs random | {n_episodes} episodes")
    print(f"{'='*60}\n")

    # Agents
    def idle_agent(obs, config):
        """Κάνει IDLE για όλα — worst case survival."""
        return {uid: "IDLE" for uid, d in obs.robots.items() if d[4] == obs.player}

    def north_agent(obs, config):
        """Κινείται πάντα βόρεια — simple survival heuristic."""
        from env.helpers import has_road
        actions = {}
        for uid, d in obs.robots.items():
            if d[4] != obs.player:
                continue
            col, row = d[1], d[2]
            jump_cd = d[6] if len(d) > 6 else 0
            if has_road(obs, config, col, row, "NORTH"):
                actions[uid] = "NORTH"
            elif jump_cd == 0:
                actions[uid] = "JUMP_NORTH"
            else:
                actions[uid] = "IDLE"
        return actions

    our_agent = {"random": None, "idle": idle_agent, "north": north_agent}[agent_type]

    # Συλλογή στατιστικών
    episode_lengths = []
    reward_values   = []         # τιμές reward_env στο done=True
    reward_all      = []         # ΟΛΑ τα reward_env (και non-terminal)
    death_causes    = Counter()  # τι σκοτώνει τον agent
    win_count       = 0
    draw_count      = 0
    loss_count      = 0

    for ep in range(n_episodes):
        env     = make("crawl", configuration={"randomSeed": random.randint(0, 9999)})
        trainer = env.train([None, "random"])
        obs     = trainer.reset()
        config  = env.configuration

        step      = 0
        ep_reward = 0.0
        prev_factory_row = None

        while True:
            # ── Factory position tracking ─────────────────────────────────────
            f_uid, f_data = my_factory(obs)
            if f_data is not None:
                factory_row = f_data[2]
                prev_factory_row = factory_row
                south = obs.southBound
                margin = factory_row - south  # πόσες σειρές πάνω από το south

            # ── Action ────────────────────────────────────────────────────────
            if our_agent is None:
                # random: τίποτα → trainer χρησιμοποιεί random agent για εμάς
                actions = {}
                for uid, d in obs.robots.items():
                    if d[4] == obs.player:
                        actions[uid] = random.choice(["NORTH","SOUTH","EAST","WEST","IDLE"])
            else:
                actions = our_agent(obs, config)

            obs_new, reward_env, done, info = trainer.step(actions)
            reward_all.append(reward_env)
            ep_reward += reward_env
            step += 1

            if done:
                episode_lengths.append(step)
                reward_values.append(reward_env)
                ep_reward_terminal = reward_env

                # Κατηγοριοποίηση αποτελέσματος
                if reward_env > 0:
                    win_count += 1
                    outcome = "WIN ✓"
                elif reward_env == 0:
                    draw_count += 1
                    outcome = "DRAW"
                else:
                    loss_count += 1
                    outcome = "LOSS ✗"

                # Τι σκοτώθηκε; Ελέγχουμε αν η factory μας επιβίωσε
                f_uid_new, f_data_new = my_factory(obs_new)
                if f_data_new is None:
                    death_causes["factory_dead"] += 1
                else:
                    death_causes["factory_alive"] += 1

                if ep < 5 or reward_env > 0:  # λεπτομέρειες για τα πρώτα 5
                    print(f"  Ep {ep+1:2d}: {outcome} | steps={step:3d} | "
                          f"reward_env={reward_env:+.4f} | "
                          f"ep_total_reward={ep_reward:.3f}")
                    print(f"         info={info}")

                break

            obs = obs_new

        if (ep + 1) % 5 == 0:
            print(f"  --- Ep {ep+1}: avg_steps={sum(episode_lengths)/len(episode_lengths):.1f} "
                  f"wins={win_count} draws={draw_count} losses={loss_count} ---")

    # ── Σύνοψη ────────────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f" ΑΠΟΤΕΛΕΣΜΑΤΑ ({n_episodes} episodes)")
    print(f"{'─'*60}")
    print(f"  Νίκες:   {win_count:3d} / {n_episodes}  ({100*win_count/n_episodes:.1f}%)")
    print(f"  Ισοπαλίες: {draw_count:3d} / {n_episodes}  ({100*draw_count/n_episodes:.1f}%)")
    print(f"  Ήττες:   {loss_count:3d} / {n_episodes}  ({100*loss_count/n_episodes:.1f}%)")
    print()
    print(f"  Μέσο μήκος episode: {sum(episode_lengths)/len(episode_lengths):.1f} steps")
    print(f"  Min/Max steps:      {min(episode_lengths)} / {max(episode_lengths)}")
    print()
    print(f"  Terminal reward_env τιμές:")
    for v in sorted(set(reward_values)):
        count = reward_values.count(v)
        print(f"    {v:+.6f}  ×{count}")
    print()
    print(f"  Non-terminal reward_env range: "
          f"[{min(reward_all):.4f}, {max(reward_all):.4f}]")
    non_zero = [r for r in reward_all if r != 0.0]
    if non_zero:
        print(f"  Non-zero non-terminal rewards: {len(non_zero)} "
              f"(πρώτα 5: {non_zero[:5]})")
    else:
        print(f"  Όλα τα non-terminal rewards = 0.0")
    print()
    print(f"  Factory status στο done: {dict(death_causes)}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Τεστ 1: random vs random — baseline (τι αναμένουμε: ~50% wins)
    run_diagnostic(n_episodes=20, agent_type="random")

    # Τεστ 2: idle vs random — worst case (αναμένουμε: 0% wins)
    run_diagnostic(n_episodes=20, agent_type="idle")

    # Τεστ 3: north vs random — simple survival (αναμένουμε: βελτίωση)
    run_diagnostic(n_episodes=20, agent_type="north")