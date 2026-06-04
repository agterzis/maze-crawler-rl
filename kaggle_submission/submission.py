"""
submission.py — Maze Crawler RL Agent
======================================
CNN-only PPO agent trained με curriculum learning.
Υποβολή για το Kaggle Maze Crawler competition.

Η δομή του tar.gz:
    submission.py   ← αυτό το αρχείο
    weights.pt      ← model weights (final_cnn_only.pt)
    models/         ← encoder, memory, policy code
    env/            ← observation, helpers code
"""

import os
import sys

# Προσθέτουμε τον φάκελο της submission στο Python path
# ώστε να βρίσκει τα models/ και env/ modules
_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)

import torch
from torch.distributions import Categorical

from models.policy import build_policy, ACTIONS_BY_TYPE
from env.observation import obs_to_tensor, N_CHANNELS, N_SCALARS

# ── Global state (επιβιώνει μεταξύ calls στο ίδιο episode) ────────────────────

_policy = None      # φορτώνεται μια φορά
_hidden = None      # hidden state για LSTM/Transformer (None για CNN-only)
_device = torch.device("cpu")
_last_obs_step = -1  # για να εντοπίσουμε νέο episode


def _load_policy():
    """Φορτώνει τα weights μια φορά και αρχικοποιεί το μοντέλο."""
    global _policy, _hidden

    weights_path = os.path.join(_DIR, "weights.pt")
    ckpt = torch.load(weights_path, map_location=_device, weights_only=False)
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


# ── Κύρια συνάρτηση agent ──────────────────────────────────────────────────────

def agent(obs, config):
    """
    Η συνάρτηση που καλεί το Kaggle για κάθε step.

    Args:
        obs:    το observation object (robots, walls, crystals, κτλ.)
        config: σταθερές παιχνιδιού (width, height, episodeSteps, κτλ.)

    Returns:
        dict {uid: "ACTION"} για κάθε δικό μας robot
    """
    global _policy, _hidden, _last_obs_step

    # Φόρτωση model αν είναι η πρώτη φορά
    if _policy is None:
        _load_policy()

    # Εντοπισμός νέου episode: το step μηδενίστηκε ή ο agent καλείται ξανά από 0
    current_step = getattr(obs, "step", 0)
    if current_step <= _last_obs_step:
        # Νέο episode — μηδένισε το hidden state
        _hidden = _policy.init_hidden(1, _device)
    _last_obs_step = current_step

    # Μετατροπή obs σε tensor
    grid, scalars = obs_to_tensor(obs, config, current_step)
    g = grid.to(_device).unsqueeze(0).unsqueeze(0)     # (1, 1, 15, 20, 20)
    s = scalars.to(_device).unsqueeze(0).unsqueeze(0)  # (1, 1, 4)

    # Βρες τα δικά μας robots
    robots_own = {uid: d for uid, d in obs.robots.items() if d[4] == obs.player}

    actions = {}
    if not robots_own:
        return actions

    with torch.no_grad():
        for uid, data in robots_own.items():
            rtype = data[0]

            logits, _, h_new = _policy(g, [rtype], _hidden, s)
            logit = logits[rtype].squeeze()

            # Deterministic (argmax) για submission — πιο σταθερή συμπεριφορά
            a_idx = logit.argmax().item()
            actions[uid] = ACTIONS_BY_TYPE[rtype][a_idx]

            # Ενημέρωση hidden state μόνο από τη Factory
            if rtype == 0:  # FACTORY = 0
                _hidden = h_new

    return actions