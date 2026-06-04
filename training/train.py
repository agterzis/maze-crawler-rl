"""
training/train.py
=================
PPO Training Loop για το Maze Crawler

Αυτό είναι το ΘΕΜΑ 3 της εργασίας: Deep Reinforcement Learning.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 ΘΕΩΡΙΑ: PPO (Proximal Policy Optimization)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Το βασικό πρόβλημα του RL:
  Θέλουμε να ενημερώσουμε την policy π_θ με gradient ascent.
  Αλλά αν κάνουμε πολύ μεγάλο update, η policy μπορεί να
  "καταρρεύσει" — να ξεχάσει ό,τι έμαθε και να γίνει χειρότερη.

Η λύση PPO (Schulman et al., 2017):
  Αντί να κάνουμε απεριόριστο update, "κλιπάρουμε" το ratio
  old_policy / new_policy ώστε να μην αλλάξει πολύ.

  Ratio:  r_t(θ) = π_θ(a|s) / π_θ_old(a|s)
  Clip:   L_CLIP = E[ min(r_t * A_t, clip(r_t, 1-ε, 1+ε) * A_t) ]

  Όπου ε = 0.2 συνήθως: ο ratio δεν μπορεί να βγει εκτός [0.8, 1.2].

Advantage (A_t):
  "Πόσο καλύτερη/χειρότερη ήταν η action από αυτό που περίμενε ο critic"
  Χρησιμοποιούμε GAE (Generalized Advantage Estimation):
  A_t = Σ (γλ)^k * δ_{t+k}   όπου δ_t = r_t + γV(s_{t+1}) - V(s_t)

Συνολική loss:
  L = -L_CLIP + c1 * L_VALUE - c2 * H(π)
  Όπου:
    L_VALUE = MSE(V(s), V_target)   ← critic loss
    H(π) = -Σ π log π               ← entropy bonus (ενθαρρύνει εξερεύνηση)
    c1, c2 = hyperparameters

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 TRAINING LOOP
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  ┌─────────────────────────────────────────────────────┐
  │  Για κάθε iteration:                                │
  │    1. COLLECT: τρέξε N steps με την τρέχουσα policy │
  │       → αποθήκευσε (obs, action, reward, value, ...) │
  │    2. GAE: υπολόγισε advantages                     │
  │    3. UPDATE: K φορές PPO gradient update           │
  │    4. Αξιολόγησε vs opponent                        │
  └─────────────────────────────────────────────────────┘

Αντίπαλοι (curriculum):
  Φάση 1: vs random          → μαθαίνει βασική επιβίωση
  Φάση 2: vs heuristic v1    → μαθαίνει maze navigation
  Φάση 3: vs heuristic v2    → μαθαίνει resource collection
  Φάση 4: vs self (old ckpt) → γενίκευση (self-play)
"""

import os
import sys
import time
import random
import argparse
import yaml
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).parent.parent))

from kaggle_environments import make

from env.observation import obs_to_tensor, N_CHANNELS, N_SCALARS
from env.helpers     import my_robots, my_factory, FACTORY, SCOUT, WORKER, MINER
from models.policy   import build_policy, ACTIONS_BY_TYPE


# ══════════════════════════════════════════════════════════════════════════════
# 1. REWARD SHAPING
# ══════════════════════════════════════════════════════════════════════════════

class RewardShaper:
    """
    Μετατρέπει τα raw signals του environment σε πλουσιότερο reward.

    Γιατί χρειαζόμαστε reward shaping;
    Το παιχνίδι έχει sparse reward: κερδίζεις/χάνεις μόνο στο τέλος.
    Ο agent δεν μαθαίνει τίποτα μέχρι να τελειώσει το episode.
    Με dense shaping: feedback σε κάθε step → γρηγορότερη μάθηση.

    Ισορροπία: πολύ dense shaping → ο agent "hacks" το reward αντί
    να μαθαίνει τη σωστή στρατηγική. Χρησιμοποιούμε μικρά coefficients.
    """

    def __init__(self, cfg: dict):
        self.survival_bonus       = cfg.get("survival_bonus",       0.005)
        self.energy_coef          = cfg.get("energy_coef",          0.0001)
        self.north_bonus          = cfg.get("north_bonus",           0.02)
        self.jump_north_bonus     = cfg.get("jump_north_bonus",      0.10)
        self.danger_penalty       = cfg.get("danger_penalty",        0.05)
        self.win_reward           = cfg.get("win_reward",            5.0)
        self.lose_penalty         = cfg.get("lose_penalty",         -2.0)
        self.wall_removal_bonus   = cfg.get("wall_removal_bonus",    0.03)
        self.scout_build_bonus    = cfg.get("scout_build_bonus",     0.0)
        self.worker_build_bonus   = cfg.get("worker_build_bonus",    0.0)
        self._prev_energy         = None
        self._prev_factory_row    = None

    def reset(self):
        self._prev_energy      = None
        self._prev_factory_row = None

    def compute(self, obs, reward_env: float, done: bool,
                actions_env: dict = None) -> float:
        """
        Args:
            obs:         νέο observation μετά το step
            reward_env:  reward από το environment (energy delta)
            done:        αν τελείωσε το episode
            actions_env: {uid: action_str} — οι εντολές που στάλθηκαν

        Returns:
            shaped reward (float)

        ── Πώς λειτουργεί το reward shaping; ────────────────────────────────────
        Το environment δίνει sparse signal: πολύ αρνητικό για ήττα (~-1480),
        κοντά στο μηδέν για νίκη (~-1). Ο agent δεν μαθαίνει τίποτα μόνο
        από αυτό — χρειάζεται dense feedback σε κάθε step.

        north_bonus: ο agent ΠΡΕΠΕΙ να μάθει να κινείται βόρεια.
        Κάθε φορά που το factory κινείται βόρεια δίνουμε θετικό reward.

        wall_removal_bonus: ενθαρρύνει Workers να αφαιρούν τοίχους.
        Ο agent ΔΕΝ ξέρει ότι οι τοίχοι είναι εμπόδια χωρίς αυτό το signal.
        """
        r = 0.0

        if done:
            # Χρησιμοποιούμε threshold αντί για > 0:
            # Νίκη: reward_env ≈ -1 έως +50 (energy delta, κοντά στο μηδέν)
            # Ήττα: reward_env ≈ -490 έως -1480 (πολύ αρνητικό)
            if reward_env > -100:
                r += self.win_reward
            else:
                r += self.lose_penalty
            self._prev_energy      = None
            self._prev_factory_row = None
            return r

        # Survival bonus: απλά για να μείνει ζωντανός
        r += self.survival_bonus

        # Energy delta: ενθαρρύνει συλλογή crystals
        curr_energy = sum(
            data[3] for data in obs.robots.values()
            if data[4] == obs.player
        )
        if self._prev_energy is not None:
            delta = curr_energy - self._prev_energy
            r += self.energy_coef * delta
        self._prev_energy = curr_energy

        # Northward progress + danger penalty
        f_uid, f_data = my_factory(obs)
        if f_data is not None:
            factory_row = f_data[2]
            margin = factory_row - obs.southBound  # rows above south

            # North bonus: ανταμείβει για κίνηση προς τα πάνω
            # JUMP_NORTH bonus: επιπλέον ανταμοιβή για επιτυχές jump (row_delta ≥ 2)
            # Ένα κανονικό NORTH βήμα κινείται 1 row. Το JUMP_NORTH πηδά 2+ rows.
            if self._prev_factory_row is not None:
                row_delta = factory_row - self._prev_factory_row
                if row_delta > 0:
                    r += self.north_bonus * row_delta        # κινήθηκε βόρεια ✓
                    if row_delta >= 2:                        # JUMP_NORTH επιτυχές
                        r += self.jump_north_bonus
                elif row_delta < 0:
                    r -= self.north_bonus * abs(row_delta)   # κινήθηκε νότια ✗
            self._prev_factory_row = factory_row

            # Danger penalty: εκθετική τιμωρία όταν είναι κοντά στο south
            if margin <= 4:
                r -= self.danger_penalty * (5 - margin) / 5.0

        # Wall removal bonus + Scout/Worker build bonuses
        if actions_env:
            for action_str in actions_env.values():
                if isinstance(action_str, str):
                    if action_str.startswith("REMOVE_"):
                        r += self.wall_removal_bonus
                    elif action_str == "BUILD_SCOUT":
                        r += self.scout_build_bonus
                    elif action_str == "BUILD_WORKER":
                        r += self.worker_build_bonus

        return r


# ══════════════════════════════════════════════════════════════════════════════
# 2. ROLLOUT BUFFER
# ══════════════════════════════════════════════════════════════════════════════

class RolloutBuffer:
    """
    Αποθηκεύει trajectories κατά τα rollouts.

    Ένα trajectory είναι μια ακολουθία:
      (obs, scalars, action_idx, log_prob, value, reward, done)

    Μετά την αποθήκευση N steps, υπολογίζουμε advantages και
    εκπαιδεύουμε με PPO.

    Γιατί buffer και όχι online update;
    Το PPO χρειάζεται να δει την ΙΔΙΑ ακολουθία πολλές φορές (K epochs).
    Αν κάναμε online update, θα χρησιμοποιούσαμε κάθε transition μόνο μία
    φορά (on-policy αλλά sample-inefficient). Ο buffer επιτρέπει K passes.
    """

    def __init__(self, n_steps: int, device: torch.device):
        self.n_steps = n_steps
        self.device  = device
        self.clear()

    def clear(self):
        """Καθαρίζει τον buffer για νέο rollout."""
        self.grids      = []   # observation grids
        self.scalars    = []   # scalar features
        self.actions    = []   # {rtype: action_idx}
        self.log_probs  = []   # {rtype: log_prob}
        self.values     = []   # V(s) από τον critic
        self.rewards    = []   # shaped rewards
        self.dones      = []   # episode end flags

    def add(self, grid, scalars, actions, log_probs, value, reward, done):
        self.grids.append(grid)
        self.scalars.append(scalars)
        self.actions.append(actions)
        self.log_probs.append(log_probs)
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)

    def is_ready(self) -> bool:
        return len(self.rewards) >= self.n_steps

    def compute_returns_and_advantages(
        self, last_value: float, gamma: float = 0.99, gae_lambda: float = 0.95
    ):
        """
        GAE (Generalized Advantage Estimation):

        δ_t = r_t + γ * V(s_{t+1}) * (1 - done_t) - V(s_t)
        A_t = Σ_{k=0}^{T-t-1} (γλ)^k * δ_{t+k}

        Returns:
          advantages: (T,) normalized advantages
          returns:    (T,) = A_t + V(s_t)  (για το value target)

        Γιατί GAE;
          Χαμηλό λ (→0): χαμηλό variance, υψηλό bias (σαν TD)
          Υψηλό λ (→1):  υψηλό variance, χαμηλό bias (σαν Monte Carlo)
          λ=0.95: καλή ισορροπία
        """
        T = len(self.rewards)
        advantages = np.zeros(T, dtype=np.float32)
        gae = 0.0

        for t in reversed(range(T)):
            if t == T - 1:
                next_value = last_value
                next_done  = 0.0
            else:
                next_value = self.values[t + 1]
                next_done  = float(self.dones[t + 1])

            delta = (self.rewards[t]
                     + gamma * next_value * (1.0 - float(self.dones[t]))
                     - self.values[t])
            gae = delta + gamma * gae_lambda * (1.0 - float(self.dones[t])) * gae
            advantages[t] = gae

        returns = advantages + np.array(self.values, dtype=np.float32)

        # Normalization: μειώνει variance, σταθεροποιεί training
        adv_mean, adv_std = advantages.mean(), advantages.std() + 1e-8
        advantages = (advantages - adv_mean) / adv_std

        return advantages, returns


# ══════════════════════════════════════════════════════════════════════════════
# 3. PPO UPDATE
# ══════════════════════════════════════════════════════════════════════════════

def ppo_update(
    policy:       nn.Module,
    buffer:       RolloutBuffer,
    optimizer:    torch.optim.Optimizer,
    advantages:   np.ndarray,
    returns:      np.ndarray,
    cfg:          dict,
    device:       torch.device,
) -> dict:
    """
    Εκτελεί K epochs PPO gradient updates.

    ── Δύο διαφορετικά paths ανάλογα με τον τύπο μνήμης ──────────────────────

    CNN-only (memory_type="none"):
      Κλασικό PPO minibatch shuffling. Τα timesteps είναι ανεξάρτητα μεταξύ
      τους, οπότε η τυχαία ανακάτεψη είναι σωστή.

    LSTM / Transformer (recurrent):
      ΠΡΟΒΛΗΜΑ με τυχαία ανακάτεψη:
        - Κατά rollout: old_log_prob[t] υπολογίστηκε με hidden state h_t που
          συσσωρεύτηκε από steps 0..t-1.
        - Αν ανακατέψουμε και περάσουμε step t μόνο του (hidden=None), το
          new_log_prob[t] υπολογίζεται σαν να είναι step 0.
        - Ratio exp(new-old) είναι εντελώς λάθος → policy collapse.

      ΛΥΣΗ — Recurrent PPO (episode-based update):
        Αντί για random timesteps, επεξεργαζόμαστε ΟΛΟΚΛΗΡΑ episodes.
        Για κάθε episode (seq_len = μήκος episode):
          policy(obs_seq, hidden=None) → new_log_probs για όλα τα steps
          Ο LSTM/Transformer βλέπει τη σωστή χρονική σειρά.
          Τα gradients ρέουν σωστά μέσα από την ακολουθία (BPTT).

    Returns:
      dict με μέσες τιμές losses για logging
    """
    clip_eps    = cfg.get("clip_epsilon",  0.2)
    value_coef  = cfg.get("value_coef",    0.5)
    entropy_coef= cfg.get("entropy_coef",  0.01)
    n_epochs    = cfg.get("n_epochs",      4)
    batch_size  = cfg.get("batch_size",    32)
    max_grad    = cfg.get("max_grad_norm", 0.5)

    T = len(buffer.rewards)
    adv_t = torch.FloatTensor(advantages).to(device)
    ret_t = torch.FloatTensor(returns).to(device)

    grids_t  = torch.stack(buffer.grids).to(device)    # (T, 15, 20, 20)
    scals_t  = torch.stack(buffer.scalars).to(device)  # (T, 2)

    # Μαζεύουμε old log_probs και actions για κάθε robot type
    # Απλοποίηση: επεξεργαζόμαστε μόνο τα steps όπου factory ήταν ζωντανή
    old_lp_factory = torch.FloatTensor(
        [lp.get(FACTORY, 0.0) for lp in buffer.log_probs]
    ).to(device)
    act_factory = torch.LongTensor(
        [a.get(FACTORY, 0) for a in buffer.actions]
    ).to(device)

    # Mask: steps όπου το factory ήταν ζωντανό και είχε valid action
    valid_mask = torch.BoolTensor(
        [FACTORY in a for a in buffer.actions]
    ).to(device)

    total_policy_loss = 0.0
    total_value_loss  = 0.0
    total_entropy     = 0.0
    n_updates = 0

    memory_type = getattr(policy, 'memory_type', 'none')

    if memory_type in ('lstm', 'transformer'):
        # ── Recurrent PPO: επεξεργασία ανά episode ────────────────────────────
        #
        # Βρίσκουμε τα όρια κάθε episode από τα done flags.
        # Κάθε episode επεξεργάζεται ως ΕΝΙΑΙΑ ακολουθία:
        #   policy(obs_seq, hidden=None) → hidden ξεκινά μηδέν, ακολουθεί σωστά.
        #
        # Γιατί έτσι;
        #   Κατά rollout: h_t = LSTM(x_t, h_{t-1}) — hidden συσσωρεύεται.
        #   Αν επεξεργαστούμε τυχαία steps, το new_log_prob(step_87) υπολογίζεται
        #   χωρίς context → ratio exp(new-old) εντελώς λάθος → collapse.
        #   Με ολόκληρο episode: new_log_prob(step_87) έχει τα steps 0..86 ως context.

        ep_bounds: list[tuple[int, int]] = []
        start = 0
        for i, done in enumerate(buffer.dones):
            if done:
                ep_bounds.append((start, i + 1))
                start = i + 1
        if start < T:  # τελευταίο ημιτελές episode (κόπηκε από n_steps)
            ep_bounds.append((start, T))

        for _ in range(n_epochs):
            random.shuffle(ep_bounds)  # ανακάτεψε τη σειρά episodes, όχι steps

            for (ep_s, ep_e) in ep_bounds:
                T_ep = ep_e - ep_s
                if T_ep == 0:
                    continue

                # Shape: (1, T_ep, ...) — batch=1, seq=ολόκληρο episode
                obs_seq  = grids_t[ep_s:ep_e].unsqueeze(0)   # (1, T_ep, 15, 20, 20)
                scal_seq = scals_t[ep_s:ep_e].unsqueeze(0)   # (1, T_ep, 2)

                # Forward: hidden=None → αρχίζει από μηδέν (σωστό για αρχή episode)
                logits_d, vals_ep, _ = policy(obs_seq, [FACTORY], hidden=None, scalars=scal_seq)
                logits_f = logits_d[FACTORY].squeeze(0)       # (T_ep, 12)
                vals_ep  = vals_ep.squeeze(0).squeeze(-1)     # (T_ep,)

                dist    = Categorical(logits=logits_f)
                new_lp  = dist.log_prob(act_factory[ep_s:ep_e])  # (T_ep,)
                entropy = dist.entropy()                           # (T_ep,)

                ratio  = torch.exp(new_lp - old_lp_factory[ep_s:ep_e])
                adv_ep = adv_t[ep_s:ep_e]
                vm     = valid_mask[ep_s:ep_e]

                surr1 = ratio * adv_ep
                surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv_ep

                policy_loss = -torch.min(surr1, surr2)
                if vm.any():
                    policy_loss = policy_loss[vm].mean()
                else:
                    policy_loss = policy_loss.mean()

                value_loss   = 0.5 * (vals_ep - ret_t[ep_s:ep_e]).pow(2).mean()
                entropy_loss = -entropy.mean()
                loss = policy_loss + value_coef * value_loss + entropy_coef * entropy_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), max_grad)
                optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss  += value_loss.item()
                total_entropy     += (-entropy_loss).item()
                n_updates         += 1

    else:
        # ── CNN-only: κλασικό random minibatch shuffling ───────────────────────
        #
        # Χωρίς memory: κάθε timestep είναι ανεξάρτητο.
        # Η τυχαία ανακάτεψη είναι σωστή και αποδοτική.

        for _ in range(n_epochs):
            indices = torch.randperm(T)

            for start in range(0, T, batch_size):
                idx = indices[start : start + batch_size]
                if len(idx) == 0:
                    continue

                obs_b  = grids_t[idx].unsqueeze(1)   # (batch, 1, 15, 20, 20)
                scal_b = scals_t[idx].unsqueeze(1)   # (batch, 1, 2)

                logits_d, values_b, _ = policy(obs_b, [FACTORY], scalars=scal_b)
                logits_f = logits_d[FACTORY].squeeze(1)   # (batch, 12)
                values_b = values_b.squeeze(1).squeeze(1) # (batch,)

                dist    = Categorical(logits=logits_f)
                new_lp  = dist.log_prob(act_factory[idx])
                entropy = dist.entropy()

                ratio = torch.exp(new_lp - old_lp_factory[idx])
                adv_b = adv_t[idx]
                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv_b

                policy_loss = -torch.min(surr1, surr2)
                vm = valid_mask[idx]
                if vm.any():
                    policy_loss = policy_loss[vm].mean()
                else:
                    policy_loss = policy_loss.mean()

                value_loss   = 0.5 * (values_b - ret_t[idx]).pow(2).mean()
                entropy_loss = -entropy.mean()
                loss = policy_loss + value_coef * value_loss + entropy_coef * entropy_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), max_grad)
                optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss  += value_loss.item()
                total_entropy     += (-entropy_loss).item()
                n_updates         += 1

    n = max(n_updates, 1)
    return {
        "policy_loss": total_policy_loss / n,
        "value_loss":  total_value_loss  / n,
        "entropy":     total_entropy     / n,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. HEURISTIC OPPONENTS (για curriculum)
# ══════════════════════════════════════════════════════════════════════════════

def make_heuristic_v1():
    """Bug-move: factory πάει βόρεια, αποφεύγει walls."""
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
    """Bug-move factory + scout που μαζεύει crystals."""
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
                else:
                    actions[uid] = "WEST" if has_road(obs, config, col, row, "WEST") else "IDLE"

            elif rtype == SCOUT and f_data is not None:
                fc, fr = f_data[1], f_data[2]
                state  = _tabu.setdefault(uid, {"target": None, "tabu": []})
                target = (fc, fr) if energy >= 75 else None

                if energy >= 75:
                    for d in ("NORTH","SOUTH","EAST","WEST"):
                        nc, nr = neighbor(col, row, d)
                        if (nc, nr) == (fc, fr) and has_road(obs, config, col, row, d):
                            actions[uid] = f"TRANSFER_{d}"
                            break

                if uid not in actions:
                    crystal = nearest_crystal(obs, col, row)
                    if target is None:
                        target = (crystal[0], crystal[1]) if crystal else (col, row+5)
                    if state["target"] != target:
                        state["target"] = target; state["tabu"] = []
                    tc, tr = target
                    cands = []
                    for d in ("NORTH","SOUTH","EAST","WEST"):
                        if not has_road(obs, config, col, row, d): continue
                        nc, nr = neighbor(col, row, d)
                        if (nc, nr) in state["tabu"]: continue
                        cands.append((abs(nc-tc)+abs(nr-tr), d))
                    if cands:
                        cands.sort()
                        actions[uid] = cands[0][1]
                        state["tabu"] = (state["tabu"] + [(col,row)])[-2:]
                    else:
                        state["tabu"] = []; actions[uid] = "IDLE"
        return actions
    return agent


def make_idle():
    """
    Αντίπαλος που κάνει IDLE για όλα — ο πιο αδύναμος δυνατός.

    Γιατί τον χρειαζόμαστε;
    Ο "random" αντίπαλος της Kaggle ΔΕΝ είναι τυχαίος — είναι heuristic
    που πάει πάντα βόρεια και χτίζει Workers. Ένας agent με τυχαία αρχικά
    βάρη δεν μπορεί να τον νικήσει. Χρησιμοποιούμε τον idle ως Phase 0
    ώστε ο agent να μάθει το βασικό: "μην πεθαίνεις από το scroll".
    """
    def agent(obs, config):
        return {uid: "IDLE"
                for uid, d in obs.robots.items()
                if d[4] == obs.player}
    return agent


OPPONENT_REGISTRY = {
    "idle":         make_idle,
    "random":       "random",
    "heuristic_v1": make_heuristic_v1,
    "heuristic_v2": make_heuristic_v2,
}


# ══════════════════════════════════════════════════════════════════════════════
# 5. TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════════════

def train(cfg: dict):
    """
    Κύρια training function.

    Args:
        cfg: dict με hyperparameters (από YAML config file)
    """

    # ── Setup ─────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Αποθήκευση checkpoints και logs
    run_name = cfg.get("run_name", "run")
    save_dir = Path(cfg.get("save_dir", "results")) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=str(save_dir / "tb"))
    print(f"TensorBoard: tensorboard --logdir {save_dir/'tb'}")

    # Reproducibility
    seed = cfg.get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # ── Policy ────────────────────────────────────────────────────────────────
    policy = build_policy(
        encoder_size = cfg.get("encoder_size", "medium"),
        memory_type  = cfg.get("memory_type",  "lstm"),
        feature_dim  = cfg.get("feature_dim",  256),
        hidden_dim   = cfg.get("hidden_dim",   256),
        in_channels  = N_CHANNELS,
        n_scalars    = N_SCALARS,
    ).to(device)

    # BC warmstart: φόρτωση pre-trained checkpoint αν υπάρχει
    pretrain_ckpt = cfg.get("pretrain_checkpoint", None)
    if pretrain_ckpt and Path(pretrain_ckpt).exists():
        pt = torch.load(pretrain_ckpt, map_location=device, weights_only=False)
        policy.load_state_dict(pt["policy_state"])
        print(f"\nLoaded BC warmstart from: {pretrain_ckpt}")
    elif pretrain_ckpt:
        print(f"\nWARNING: pretrain_checkpoint not found: {pretrain_ckpt}")

    print(f"\nPolicy:\n{policy}")

    optimizer = optim.Adam(
        policy.parameters(),
        lr=cfg.get("lr", 3e-4),
        eps=1e-5,
    )

    # Learning rate scheduler: μειώνει το lr σταδιακά
    total_updates = cfg.get("total_timesteps", 1_000_000) // cfg.get("n_steps", 128)
    scheduler = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.1, total_iters=total_updates
    )

    # ── Curriculum opponents ───────────────────────────────────────────────────
    curriculum = cfg.get("curriculum", [
        {"opponent": "random",       "until_winrate": 0.6},
        {"opponent": "heuristic_v1", "until_winrate": 0.6},
        {"opponent": "heuristic_v2", "until_winrate": 0.55},
        {"opponent": "heuristic_v2", "until_winrate": 1.1},  # τελευταία φάση
    ])
    curr_phase    = 0
    winrate_deque = deque(maxlen=50)  # rolling win rate (τελευταία 50 episodes)

    def current_opponent():
        opp = curriculum[curr_phase]["opponent"]
        if opp == "random":
            return "random"
        return OPPONENT_REGISTRY[opp]()

    # ── Buffer & reward shaper ─────────────────────────────────────────────────
    n_steps   = cfg.get("n_steps", 128)
    buffer    = RolloutBuffer(n_steps, device)
    shaper    = RewardShaper(cfg.get("reward", {}))

    # ── Metrics ───────────────────────────────────────────────────────────────
    global_step  = 0
    n_episodes   = 0
    best_winrate = 0.0

    # ── Main loop ─────────────────────────────────────────────────────────────
    print(f"\nΞεκινά training — phase 0: vs {curriculum[0]['opponent']}")
    print(f"Total timesteps: {cfg.get('total_timesteps', 1_000_000):,}\n")

    while global_step < cfg.get("total_timesteps", 1_000_000):

        # Επιλογή αντιπάλου για αυτό το rollout
        opponent = current_opponent()

        # Δημιουργία environment και trainer
        env     = make("crawl", configuration={"randomSeed": random.randint(0, 10000)})
        trainer = env.train([None, opponent])

        obs      = trainer.reset()
        hidden   = policy.init_hidden(1, device)
        shaper.reset()
        ep_reward = 0.0
        ep_steps  = 0

        # Rollout: συλλέγουμε n_steps transitions
        while not buffer.is_ready():
            # Observation → tensor
            grid, scalars = obs_to_tensor(obs, env.configuration, ep_steps)
            grid    = grid.to(device)
            scalars = scalars.to(device)

            # Policy: επιλογή action
            robots_own = {uid: d for uid, d in obs.robots.items()
                         if d[4] == obs.player}

            with torch.no_grad():
                actions_env = {}   # {uid: action_string} για το environment
                actions_idx = {}   # {rtype: action_idx} για training
                log_probs   = {}   # {rtype: log_prob}
                val         = 0.0  # V(s_t) — από Factory, ή 0 αν δεν υπάρχει

                if robots_own:
                    g = grid.unsqueeze(0).unsqueeze(0)      # (1,1,15,20,20)
                    s = scalars.unsqueeze(0).unsqueeze(0)   # (1,1,2)

                    # Το hidden πρέπει να ενημερώνεται ΜΙΑ ΦΟΡΑ ανά env step,
                    # όχι μία φορά ανά robot. Αλλιώς το LSTM "τρέχει" N φορές
                    # πιο γρήγορα από ότι περιμένουμε (N = αριθμός robots).
                    #
                    # Λύση: όλα τα robots βλέπουν το ΙΔΙΟ hidden (πριν το step).
                    # Μόνο το Factory ενημερώνει το hidden για το επόμενο step.
                    hidden_this_step = hidden

                    for uid, data in robots_own.items():
                        rtype = data[0]
                        logits, value_t, h_new = policy(g, [rtype], hidden_this_step, s)
                        logit = logits[rtype].squeeze()

                        dist     = Categorical(logits=logit)
                        a_sample = dist.sample()
                        lp       = dist.log_prob(a_sample).item()
                        a_idx    = a_sample.item()

                        actions_env[uid]   = ACTIONS_BY_TYPE[rtype][a_idx]
                        actions_idx[rtype] = a_idx
                        log_probs[rtype]   = lp

                        if rtype == FACTORY:
                            # Κρατάμε value και νέο hidden μόνο από το Factory
                            val    = value_t.squeeze().item()
                            hidden = h_new

            # Step environment
            obs_new, reward_env, done, info = trainer.step(actions_env)
            reward = shaper.compute(obs_new if not done else obs, reward_env, done, actions_env)

            # Αποθήκευση στον buffer
            buffer.add(grid, scalars, actions_idx, log_probs, val, reward, done)

            ep_reward += reward
            ep_steps  += 1
            global_step += 1
            obs = obs_new

            if done:
                # ── Win detection ──────────────────────────────────────────────
                # ΣΗΜΑΝΤΙΚΟ: το reward_env ΔΕΝ είναι -1/0/1.
                #
                # Το crawl environment επιστρέφει energy deltas:
                #   Ενεργό step:  delta = total_energy_now - total_energy_prev  (~-1)
                #   Τελικό (νίκη): delta = sum(our_energy) - prev_sum   (~-1 έως +30)
                #   Τελικό (ήττα): delta = (step-episodeSteps-1) - prev_sum  (~ -1480)
                #
                # Αποτέλεσμα: νίκη και ήττα έχουν πολύ διαφορετική κλίμακα,
                # αλλά η νίκη μπορεί να έχει ΑΡΝΗΤΙΚΟ reward_env (αν δεν
                # μαζέψαμε crystal εκείνο το step). Γι' αυτό ελέγχουμε με threshold:
                #   ήττα: ~ -1480 έως -490  (πολύ αρνητικό)
                #   νίκη: ~ -1 έως +50      (κοντά στο μηδέν)
                #   ισοπαλία: ~ 0.5         (tiebreak)
                won = reward_env > -100
                winrate_deque.append(float(won))
                n_episodes += 1
                writer.add_scalar("episode/reward",   ep_reward, global_step)
                writer.add_scalar("episode/length",   ep_steps,  global_step)
                writer.add_scalar("episode/win",      float(won),global_step)

                if n_episodes % 10 == 0:
                    wr = np.mean(winrate_deque)
                    print(f"  Step {global_step:>8,} | Episode {n_episodes:>5} | "
                          f"WinRate {wr:.2f} | Phase {curr_phase} "
                          f"({curriculum[curr_phase]['opponent']})")

                    # Best-checkpoint saving: μόνο στην ΤΕΛΙΚΗ φάση (vs heuristic_v1)
                    # ώστε να κρατάμε το peak WinRate και να αποφεύγουμε το RL overfitting.
                    is_final_phase = (curr_phase == len(curriculum) - 1)
                    if (is_final_phase and len(winrate_deque) >= 30
                            and wr > best_winrate):
                        best_winrate = wr
                        torch.save({
                            "global_step":  global_step,
                            "policy_state": policy.state_dict(),
                            "cfg":          cfg,
                            "best_winrate": best_winrate,
                        }, save_dir / "best.pt")
                        print(f"    ★ New best WinRate {wr:.2f} → saved best.pt")

                # Curriculum: αν φτάσουμε το win rate threshold, επόμενη φάση
                if (len(winrate_deque) >= 20
                        and np.mean(winrate_deque) >= curriculum[curr_phase]["until_winrate"]
                        and curr_phase < len(curriculum) - 1):
                    curr_phase += 1
                    winrate_deque.clear()
                    print(f"\n  → Curriculum phase {curr_phase}: "
                          f"vs {curriculum[curr_phase]['opponent']}\n")

                # Restart episode
                env     = make("crawl", configuration={"randomSeed": random.randint(0, 10000)})
                trainer = env.train([None, current_opponent()])
                obs     = trainer.reset()
                hidden  = policy.init_hidden(1, device)
                shaper.reset()
                ep_reward = 0.0
                ep_steps  = 0

        # ── PPO Update ────────────────────────────────────────────────────────
        # Εκτίμηση της αξίας του τελευταίου state (bootstrap)
        grid_last, sc_last = obs_to_tensor(obs, env.configuration, ep_steps)
        g = grid_last.to(device).unsqueeze(0).unsqueeze(0)
        s = sc_last.to(device).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            _, last_val_t, _ = policy(g, [FACTORY], hidden, s)
            last_value = last_val_t.squeeze().item()

        advantages, returns = buffer.compute_returns_and_advantages(
            last_value,
            gamma      = cfg.get("gamma",      0.99),
            gae_lambda = cfg.get("gae_lambda",  0.95),
        )

        # Entropy linear decay: high exploration early, focus late
        _e_start = cfg.get("entropy_coef_start", cfg.get("entropy_coef", 0.01))
        _e_end   = cfg.get("entropy_coef_end",   cfg.get("entropy_coef", 0.01))
        _frac    = min(global_step / max(cfg.get("total_timesteps", 1_000_000), 1), 1.0)
        cfg["entropy_coef"] = _e_start + (_e_end - _e_start) * _frac

        losses = ppo_update(policy, buffer, optimizer, advantages, returns, cfg, device)
        scheduler.step()
        buffer.clear()

        writer.add_scalar("train/policy_loss", losses["policy_loss"], global_step)
        writer.add_scalar("train/value_loss",  losses["value_loss"],  global_step)
        writer.add_scalar("train/entropy",     losses["entropy"],     global_step)
        writer.add_scalar("train/entropy_coef", cfg["entropy_coef"],  global_step)
        writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], global_step)

        # Checkpoint
        if global_step % cfg.get("save_every", 50_000) == 0:
            ckpt_path = save_dir / f"checkpoint_{global_step}.pt"
            torch.save({
                "global_step":  global_step,
                "policy_state": policy.state_dict(),
                "optim_state":  optimizer.state_dict(),
                "cfg":          cfg,
            }, ckpt_path)
            print(f"  Saved checkpoint: {ckpt_path}")

    # Final checkpoint
    torch.save({
        "global_step":  global_step,
        "policy_state": policy.state_dict(),
        "cfg":          cfg,
    }, save_dir / "final.pt")
    writer.close()
    print(f"\nTraining complete! Steps: {global_step:,}")
    print(f"Results saved in: {save_dir}")


# ══════════════════════════════════════════════════════════════════════════════
# 6. ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config file")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    train(cfg)