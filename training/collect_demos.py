"""
training/collect_demos.py
==========================
Μαζεύει demonstration data από τον BFS teacher για Behavioral Cloning.

Χρήση:
    python training/collect_demos.py --n_games 500 --out data/demos.pkl

Έξοδος:
    data/demos.pkl — λίστα από (grid, scalars, actions_per_robot_type) tuples
    Κάθε tuple: ένα step από ένα παιχνίδι

Εκτιμώμενος χρόνος: ~15 λεπτά για 500 παιχνίδια
"""

import sys, argparse, pickle, random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from kaggle_environments import make
from env.observation import obs_to_tensor
from models.policy import ACTIONS_BY_TYPE

# Import BFS teacher — ο ΚΑΛΥΤΕΡΟΣ (92% στο tournament), submission_bfs.py
teacher_code = (Path(__file__).parent.parent /
                "kaggle_submission/submission_bfs.py").read_text()
exec(teacher_code, globals())
teacher = agent  # the BFS agent function

# Αντίπαλοι — mix heuristic_v1 + random για diversity
# heuristic_v1: δυνατός αντίπαλος, αναγκάζει τον teacher να τρέχει βόρεια γρήγορα
# random: ποικιλία στις καταστάσεις
OPPONENTS = None  # ορίζεται παρακάτω ανάλογα με το --opponent arg

# Action index lookup: action_string → index για κάθε robot type
ACTION_TO_IDX = {
    rt: {a: i for i, a in enumerate(actions)}
    for rt, actions in ACTIONS_BY_TYPE.items()
}


def collect_game(seed: int, opponent) -> list:
    """Τρέχει ένα παιχνίδι και επιστρέφει list of (grid, scalars, action_dict)."""
    env     = make("crawl", configuration={"randomSeed": seed})
    trainer = env.train([None, opponent])
    obs     = trainer.reset()

    records = []
    ep_step = 0

    while True:
        grid, scalars = obs_to_tensor(obs, env.configuration, ep_step)

        # Πάρε τις ενέργειες του teacher
        acts_str = teacher(obs, env.configuration)  # {uid: "ACTION_STRING"}

        # Μετέτρεψε σε {robot_type: action_index}
        acts_idx = {}
        for uid, action_str in acts_str.items():
            if uid not in obs.robots:
                continue
            rt = obs.robots[uid][0]
            if action_str in ACTION_TO_IDX.get(rt, {}):
                acts_idx[rt] = ACTION_TO_IDX[rt][action_str]

        # Αποθήκευσε μόνο αν έχουμε τουλάχιστον την Factory action
        if 0 in acts_idx:  # FACTORY = 0
            records.append((grid, scalars, acts_idx))

        obs, reward, done, _ = trainer.step(acts_str)
        ep_step += 1
        if done:
            break

    return records


def make_heuristic_v1():
    from env.helpers import has_road, FACTORY as F
    def _agent(obs, config):
        actions = {}
        for uid, data in obs.robots.items():
            if data[4] != obs.player: continue
            rt, col, row = data[0], data[1], data[2]
            jcd = data[6] if len(data) > 6 else 0
            if rt == F:
                if has_road(obs, config, col, row, "NORTH"): actions[uid] = "NORTH"
                elif jcd == 0: actions[uid] = "JUMP_NORTH"
                elif has_road(obs, config, col, row, "EAST"): actions[uid] = "EAST"
                elif has_road(obs, config, col, row, "WEST"): actions[uid] = "WEST"
                else: actions[uid] = "IDLE"
            else: actions[uid] = "NORTH"
        return actions
    return _agent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_games",  type=int, default=500)
    parser.add_argument("--out",      type=str, default="data/demos.pkl")
    parser.add_argument("--opponent", type=str, default="random",
                        choices=["random", "heuristic_v1", "mixed"],
                        help="Αντίπαλος: random, heuristic_v1, ή mixed (50/50)")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Ορισμός αντιπάλων
    h1 = make_heuristic_v1()
    if args.opponent == "heuristic_v1":
        opp_pool = [h1]
    elif args.opponent == "mixed":
        opp_pool = [h1, "random"]
    else:
        opp_pool = ["random"]

    # Αποθηκεύουμε ΑΝΑ EPISODE (list of episodes), ώστε τα recurrent μοντέλα
    # (LSTM/Transformer) να μπορούν να επεξεργαστούν ολόκληρες ακολουθίες.
    # Τα CNN-only μοντέλα απλά κάνουν flatten.
    all_episodes = []
    total_steps  = 0

    print(f"Collecting {args.n_games} demonstration games vs {args.opponent}...")
    print(f"Output: {out_path}\n")

    for game_i in range(args.n_games):
        seed     = game_i * 17 + 42
        opponent = random.choice(opp_pool)

        records = collect_game(seed, opponent)
        if records:
            all_episodes.append(records)
            total_steps += len(records)

        if (game_i + 1) % 50 == 0:
            print(f"  Game {game_i+1}/{args.n_games} | "
                  f"Episodes: {len(all_episodes)} | Total steps: {total_steps:,}")

    # Αποθήκευση
    with open(out_path, "wb") as f:
        pickle.dump(all_episodes, f)

    print(f"\nDone!")
    print(f"  Episodes collected:    {len(all_episodes):,}")
    print(f"  Total steps collected: {total_steps:,}")
    print(f"  Saved to: {out_path}")
    print(f"  File size: {out_path.stat().st_size / 1_000_000:.1f} MB")

    # Στατιστικά actions
    from collections import Counter
    factory_actions = Counter()
    scout_actions   = Counter()
    all_records = [rec for ep in all_episodes for rec in ep]
    for _, _, acts in all_records:
        if 0 in acts:
            factory_actions[ACTIONS_BY_TYPE[0][acts[0]]] += 1
        if 1 in acts:
            scout_actions[ACTIONS_BY_TYPE[1][acts[1]]] += 1

    print(f"\nFactory action distribution (top 8):")
    total = sum(factory_actions.values())
    for a, c in factory_actions.most_common(8):
        print(f"  {a:<22} {c:6,}  ({c/total*100:.1f}%)")

    print(f"\nScout action distribution (top 5):")
    total = sum(scout_actions.values()) or 1
    for a, c in scout_actions.most_common(5):
        print(f"  {a:<22} {c:6,}  ({c/total*100:.1f}%)")


if __name__ == "__main__":
    main()
