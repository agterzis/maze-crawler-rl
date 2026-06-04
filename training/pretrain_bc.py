"""
training/pretrain_bc.py
========================
Behavioral Cloning — εκπαιδεύει νευρωνικό δίκτυο να μιμείται τον BFS teacher.

Υποστηρίζει 3 αρχιτεκτονικές (fair comparison):
  - CNN-only:    flat shuffled samples (memoryless)
  - CNN+LSTM:    per-episode sequential (BPTT)
  - CNN+Transformer: per-episode sequential (attention)

Ο BFS teacher παίζει σχεδόν αποκλειστικά με τη Factory (pathfinding),
οπότε το BC εκπαιδεύει την Factory policy — το ίδιο σημείο σύγκρισης
και για τις 3 αρχιτεκτονικές.

Χρήση:
    python training/pretrain_bc.py --demos data/demos_bfs.pkl \
        --memory none        --out results/bc_cnn.pt
    python training/pretrain_bc.py --demos data/demos_bfs.pkl \
        --memory lstm        --out results/bc_lstm.pt
    python training/pretrain_bc.py --demos data/demos_bfs.pkl \
        --memory transformer --out results/bc_transformer.pt
"""

import sys, argparse, pickle, random, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.policy   import build_policy, ACTIONS_BY_TYPE
from env.observation import N_CHANNELS, N_SCALARS

FACTORY = 0


# ══════════════════════════════════════════════════════════════════════════════
# CNN-only: flat dataset
# ══════════════════════════════════════════════════════════════════════════════

class FactoryFlatDataset(Dataset):
    """Flat samples (grid, scalars, factory_action) — για CNN-only."""
    def __init__(self, episodes):
        self.samples = []
        for ep in episodes:
            for grid, scalars, acts in ep:
                if FACTORY in acts:
                    self.samples.append((grid, scalars, acts[FACTORY]))
        print(f"  Flat dataset: {len(self.samples):,} Factory samples")

    def __len__(self):  return len(self.samples)
    def __getitem__(self, i):  return self.samples[i]


# ══════════════════════════════════════════════════════════════════════════════
# Training — CNN-only (flat, fast)
# ══════════════════════════════════════════════════════════════════════════════

def train_flat(policy, episodes, device, args, out_path):
    random.shuffle(episodes)
    split = int(len(episodes) * 0.9)
    train_ds = FactoryFlatDataset(episodes[:split])
    val_ds   = FactoryFlatDataset(episodes[split:])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False)

    optimizer = optim.Adam(policy.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                                                     eta_min=args.lr * 0.1)
    criterion = nn.CrossEntropyLoss()
    hidden = policy.init_hidden(1, device)
    best_acc = 0.0

    print(f"\n{'Epoch':>6} {'TrainLoss':>11} {'ValLoss':>10} {'ValAcc':>9} {'LR':>10}")
    print("─" * 52)

    for epoch in range(1, args.epochs + 1):
        policy.train(); tl, nb = 0.0, 0
        for grids, scalars, acts in train_loader:
            grids   = grids.to(device).unsqueeze(1)     # (B,1,15,20,20)
            scalars = scalars.to(device).unsqueeze(1)   # (B,1,4)
            acts    = acts.to(device)
            logits_d, _, _ = policy(grids, [FACTORY], hidden, scalars)
            logits = logits_d[FACTORY].squeeze(1)       # (B, n_actions)
            loss = criterion(logits, acts)
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            tl += loss.item(); nb += 1
        tl /= max(nb, 1)

        policy.eval(); vl, vn, corr, tot = 0.0, 0, 0, 0
        with torch.no_grad():
            for grids, scalars, acts in val_loader:
                grids   = grids.to(device).unsqueeze(1)
                scalars = scalars.to(device).unsqueeze(1)
                acts    = acts.to(device)
                logits_d, _, _ = policy(grids, [FACTORY], hidden, scalars)
                logits = logits_d[FACTORY].squeeze(1)
                vl += criterion(logits, acts).item(); vn += 1
                corr += (logits.argmax(1) == acts).sum().item(); tot += len(acts)
        vl /= max(vn, 1); acc = corr / max(tot, 1)
        print(f"{epoch:>6} {tl:>11.4f} {vl:>10.4f} {acc:>8.1%} "
              f"{optimizer.param_groups[0]['lr']:>10.2e}")
        scheduler.step()
        if acc > best_acc:
            best_acc = acc
            _save(policy, out_path, args, best_acc)
    print(f"\nBest Factory accuracy: {best_acc:.1%}")


# ══════════════════════════════════════════════════════════════════════════════
# Training — recurrent (LSTM/Transformer, per-episode sequential)
# ══════════════════════════════════════════════════════════════════════════════

def train_recurrent(policy, episodes, device, args, out_path):
    random.shuffle(episodes)
    split = int(len(episodes) * 0.9)
    train_eps, val_eps = episodes[:split], episodes[split:]
    print(f"  Train episodes: {len(train_eps)} | Val episodes: {len(val_eps)}")

    optimizer = optim.Adam(policy.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                                                     eta_min=args.lr * 0.1)
    criterion = nn.CrossEntropyLoss()
    best_acc = 0.0

    def episode_tensors(ep):
        grids = torch.stack([r[0] for r in ep if FACTORY in r[2]])
        scals = torch.stack([r[1] for r in ep if FACTORY in r[2]])
        acts  = torch.LongTensor([r[2][FACTORY] for r in ep if FACTORY in r[2]])
        return grids, scals, acts

    print(f"\n{'Epoch':>6} {'TrainLoss':>11} {'ValLoss':>10} {'ValAcc':>9} {'LR':>10}")
    print("─" * 52)

    for epoch in range(1, args.epochs + 1):
        policy.train(); random.shuffle(train_eps)
        tl, nb = 0.0, 0
        optimizer.zero_grad()
        for ei, ep in enumerate(train_eps):
            grids, scals, acts = episode_tensors(ep)
            if len(acts) < 2: continue
            g = grids.to(device).unsqueeze(0)    # (1, T, 15,20,20)
            s = scals.to(device).unsqueeze(0)    # (1, T, 4)
            a = acts.to(device)                  # (T,)
            hidden = policy.init_hidden(1, device)
            # Full-sequence forward (BPTT μέσα από την ακολουθία)
            logits_d, _, _ = policy(g, [FACTORY], hidden, s)
            logits = logits_d[FACTORY].squeeze(0)   # (T, n_actions)
            loss = criterion(logits, a) / args.accum
            loss.backward()
            tl += loss.item() * args.accum; nb += 1
            # Gradient accumulation πάνω σε accum episodes
            if (ei + 1) % args.accum == 0:
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step(); optimizer.zero_grad()
        tl /= max(nb, 1)

        policy.eval(); vl, vn, corr, tot = 0.0, 0, 0, 0
        with torch.no_grad():
            for ep in val_eps:
                grids, scals, acts = episode_tensors(ep)
                if len(acts) < 2: continue
                g = grids.to(device).unsqueeze(0)
                s = scals.to(device).unsqueeze(0)
                a = acts.to(device)
                hidden = policy.init_hidden(1, device)
                logits_d, _, _ = policy(g, [FACTORY], hidden, s)
                logits = logits_d[FACTORY].squeeze(0)
                vl += criterion(logits, a).item(); vn += 1
                corr += (logits.argmax(1) == a).sum().item(); tot += len(a)
        vl /= max(vn, 1); acc = corr / max(tot, 1)
        print(f"{epoch:>6} {tl:>11.4f} {vl:>10.4f} {acc:>8.1%} "
              f"{optimizer.param_groups[0]['lr']:>10.2e}")
        scheduler.step()
        if acc > best_acc:
            best_acc = acc
            _save(policy, out_path, args, best_acc)
    print(f"\nBest Factory accuracy: {best_acc:.1%}")


# ══════════════════════════════════════════════════════════════════════════════

def _save(policy, out_path, args, acc):
    torch.save({
        "global_step":  0,
        "policy_state": policy.state_dict(),
        "cfg": {
            "encoder_size": "medium",
            "memory_type":  args.memory,
            "feature_dim":  256,
            "hidden_dim":   256,
            "run_name":     f"exp_bc_{args.memory}",
        },
        "bc_accuracy": acc,
    }, out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demos",      type=str,   default="data/demos_bfs.pkl")
    parser.add_argument("--out",        type=str,   required=True)
    parser.add_argument("--memory",     type=str,   default="none",
                        choices=["none", "lstm", "transformer"])
    parser.add_argument("--epochs",     type=int,   default=15)
    parser.add_argument("--batch_size", type=int,   default=256)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--accum",      type=int,   default=8,
                        help="gradient accumulation episodes (recurrent only)")
    args = parser.parse_args()

    if torch.backends.mps.is_available():
        device = torch.device("mps");  print("Device: Apple MPS")
    elif torch.cuda.is_available():
        device = torch.device("cuda"); print(f"Device: CUDA")
    else:
        device = torch.device("cpu");  print("Device: CPU")

    print(f"\nLoading demos from {args.demos}...")
    with open(args.demos, "rb") as f:
        episodes = pickle.load(f)
    print(f"  {len(episodes):,} episodes")

    print(f"\nBuilding policy: memory={args.memory}")
    policy = build_policy(
        encoder_size="medium", memory_type=args.memory,
        feature_dim=256, hidden_dim=256,
        in_channels=N_CHANNELS, n_scalars=N_SCALARS,
    ).to(device)
    print(f"  Parameters: {sum(p.numel() for p in policy.parameters()):,}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    if args.memory == "none":
        train_flat(policy, episodes, device, args, args.out)
    else:
        train_recurrent(policy, episodes, device, args, args.out)

    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()