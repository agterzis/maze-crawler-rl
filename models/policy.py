"""
models/policy.py
================
Actor-Critic Policy — Το "μυαλό" του agent

Αυτό είναι το τελευταίο κομμάτι του νευρωνικού δικτύου.
Συνδέει τα πάντα: CNN encoder + Memory → αποφάσεις.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 ΘΕΩΡΙΑ: Τι είναι Actor-Critic;
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Στο Reinforcement Learning, ο agent μαθαίνει μέσα από αλληλεπίδραση:
παρατηρεί κατάσταση → επιλέγει action → λαμβάνει reward → επαναλαμβάνει.

Ο στόχος: να μεγιστοποιήσει τo συνολικό reward.

Υπάρχουν δύο διαφορετικές "γνώσεις" που χρειαζόμαστε:

  🎭 ACTOR (= Policy):
     "Ποια action να κάνω σε αυτή την κατάσταση;"
     Εξόδος: κατανομή πιθανοτήτων πάνω από τα actions
     π(a|s) = P(action=a | state=s)

  🧮 CRITIC (= Value Function):
     "Πόσο καλή είναι αυτή η κατάσταση;"
     Εξόδος: ένας αριθμός V(s) — η εκτιμώμενη μελλοντική ανταμοιβή
     V(s) = E[Σ γ^t * r_t | s_0 = s]

Γιατί και τα δύο μαζί;
  Ο ACTOR χρειάζεται feedback: "ήταν καλή η κίνησή μου;"
  Ο CRITIC δίνει αυτό το feedback χωρίς να περιμένουμε το τέλος
  του episode — εκτιμά τη "μελλοντική αξία" άμεσα.

  Αυτό ονομάζεται Advantage:
  A(s, a) = Q(s, a) - V(s)
           = "πόσο καλύτερη/χειρότερη ήταν η action από το μέσο όρο"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 ΑΡΧΙΤΕΚΤΟΝΙΚΗ
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  obs tensor (14, 20, 20)
        │
   [CNN Encoder]           ← spatial features
        │
      (256,)
        │
   [Memory Module]         ← temporal context (LSTM ή Transformer ή None)
        │
      (256,)  ← shared "backbone" features
       ┌─────────────────────┐
       │                     │
  [Actor heads]         [Critic head]
  per robot type          single
       │                     │
  action logits           V(s) scalar

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 ACTION SPACE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Κάθε τύπος robot έχει διαφορετικό σύνολο actions.
Χρησιμοποιούμε το ίδιο policy head για όλα τα robots
του ίδιου τύπου (parameter sharing).

Factory (12 actions):
  NORTH, SOUTH, EAST, WEST,
  JUMP_NORTH, JUMP_SOUTH, JUMP_EAST, JUMP_WEST,
  BUILD_SCOUT, BUILD_WORKER, BUILD_MINER, IDLE

Scout (9 actions):
  NORTH, SOUTH, EAST, WEST,
  TRANSFER_NORTH, TRANSFER_SOUTH, TRANSFER_EAST, TRANSFER_WEST,
  IDLE

Worker (17 actions):
  NORTH, SOUTH, EAST, WEST,
  BUILD_NORTH, BUILD_SOUTH, BUILD_EAST, BUILD_WEST,
  REMOVE_NORTH, REMOVE_SOUTH, REMOVE_EAST, REMOVE_WEST,
  TRANSFER_NORTH, TRANSFER_SOUTH, TRANSFER_EAST, TRANSFER_WEST,
  IDLE

Miner (10 actions):
  NORTH, SOUTH, EAST, WEST, TRANSFORM,
  TRANSFER_NORTH, TRANSFER_SOUTH, TRANSFER_EAST, TRANSFER_WEST,
  IDLE
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Dict, List, Optional, Tuple

from models.encoder import build_encoder
from models.memory  import build_memory


# ── Action spaces ─────────────────────────────────────────────────────────────

FACTORY_ACTIONS = [
    "NORTH", "SOUTH", "EAST", "WEST",
    "JUMP_NORTH", "JUMP_SOUTH", "JUMP_EAST", "JUMP_WEST",
    "BUILD_SCOUT", "BUILD_WORKER", "BUILD_MINER",
    "IDLE",
]

SCOUT_ACTIONS = [
    "NORTH", "SOUTH", "EAST", "WEST",
    "TRANSFER_NORTH", "TRANSFER_SOUTH", "TRANSFER_EAST", "TRANSFER_WEST",
    "IDLE",
]

WORKER_ACTIONS = [
    "NORTH", "SOUTH", "EAST", "WEST",
    "BUILD_NORTH", "BUILD_SOUTH", "BUILD_EAST", "BUILD_WEST",
    "REMOVE_NORTH", "REMOVE_SOUTH", "REMOVE_EAST", "REMOVE_WEST",
    "TRANSFER_NORTH", "TRANSFER_SOUTH", "TRANSFER_EAST", "TRANSFER_WEST",
    "IDLE",
]

MINER_ACTIONS = [
    "NORTH", "SOUTH", "EAST", "WEST",
    "TRANSFORM",
    "TRANSFER_NORTH", "TRANSFER_SOUTH", "TRANSFER_EAST", "TRANSFER_WEST",
    "IDLE",
]

# Dict: robot type int → list of action strings
ACTIONS_BY_TYPE = {
    0: FACTORY_ACTIONS,   # Factory
    1: SCOUT_ACTIONS,     # Scout
    2: WORKER_ACTIONS,    # Worker
    3: MINER_ACTIONS,     # Miner
}

N_ACTIONS_BY_TYPE = {k: len(v) for k, v in ACTIONS_BY_TYPE.items()}
# = {0: 12, 1: 9, 2: 17, 3: 10}


# ── Βοηθητικό: _make_actor_head ───────────────────────────────────────────────

def _make_actor_head(feature_dim: int, n_actions: int) -> nn.Sequential:
    """
    Φτιάχνει ένα μικρό MLP για τον Actor (policy head).

    feature_dim → 128 → n_actions (logits)

    Γιατί 2-layer MLP και όχι απλό linear;
    Ένα extra hidden layer επιτρέπει μη-γραμμικές αποφάσεις:
    "αν έχω πολλή ενέργεια ΚΑΙ δεν υπάρχει scout, κτίσε scout"
    Αυτό δεν μπορεί να εκφραστεί γραμμικά.
    """
    return nn.Sequential(
        nn.Linear(feature_dim, 128),
        nn.ReLU(),
        nn.Linear(128, n_actions),
        # ΔΕΝ βάζουμε softmax εδώ!
        # Δουλεύουμε με logits (unnormalized scores).
        # Το softmax εφαρμόζεται αργότερα μέσω Categorical distribution.
        # Γιατί; Numerical stability: log(softmax(x)) = log_softmax(x)
        # είναι πιο σταθερό αριθμητικά από log(softmax(x)) ξεχωριστά.
    )


# ══════════════════════════════════════════════════════════════════════════════
# Κεντρική κλάση: ActorCriticPolicy
# ══════════════════════════════════════════════════════════════════════════════

class ActorCriticPolicy(nn.Module):
    """
    Πλήρης Actor-Critic αρχιτεκτονική για το Maze Crawler.

    Συνδέει:
      CNN Encoder   → spatial features
      Memory Module → temporal features
      Actor heads   → action distribution per robot type
      Critic head   → state value V(s)

    Args:
        encoder_size:  "small" | "medium" | "large"
        memory_type:   "none" | "lstm" | "transformer"
        feature_dim:   μέγεθος του CNN output (= memory input)
        hidden_dim:    μέγεθος memory output
    """

    def __init__(
        self,
        encoder_size: str   = "medium",
        memory_type:  str   = "lstm",
        feature_dim:  int   = 256,
        hidden_dim:   int   = 256,
        n_scalars:    int   = 2,      # step_norm + scroll_urgency
        in_channels:  int   = 15,     # 15 channels (v2)
    ):
        super().__init__()

        self.encoder_size = encoder_size
        self.memory_type  = memory_type
        self.feature_dim  = feature_dim
        self.hidden_dim   = hidden_dim
        self.n_scalars    = n_scalars

        # ── 1. CNN Encoder ────────────────────────────────────────────────────
        self.encoder = build_encoder(encoder_size, feature_dim=feature_dim,
                                     in_channels=in_channels)

        # ── 1b. Scalar projection ─────────────────────────────────────────────
        # Τα 2 scalar features (step_norm, urgency) δεν χωρούν στο CNN grid.
        # Τα προβάλλουμε σε μικρό vector και τα προσθέτουμε στα CNN features.
        # Γιατί addition και όχι concatenation;
        # Κρατάει το feature_dim σταθερό (δεν μεγαλώνει η memory).
        if n_scalars > 0:
            self.scalar_proj = nn.Sequential(
                nn.Linear(n_scalars, feature_dim),
                nn.ReLU(),
            )
        else:
            self.scalar_proj = None

        # ── 2. Memory Module ──────────────────────────────────────────────────
        self.memory = build_memory(memory_type, input_dim=feature_dim,
                                   hidden_dim=hidden_dim)

        # ── 3. Actor Heads (ένα ανά τύπο robot) ──────────────────────────────
        #
        # Parameter sharing: όλα τα Factories μοιράζονται τον ίδιο actor head,
        # όλοι οι Scouts μοιράζονται τον ίδιο, κλπ.
        # Αυτό μειώνει τις παραμέτρους και επιτρέπει γενίκευση:
        # "αυτό που μαθαίνω για ένα Scout ισχύει για όλους τους Scouts"
        #
        self.actor_heads = nn.ModuleDict({
            str(rtype): _make_actor_head(hidden_dim, n_actions)
            for rtype, n_actions in N_ACTIONS_BY_TYPE.items()
        })

        # ── 4. Critic Head ────────────────────────────────────────────────────
        #
        # Ένα μόνο head — η αξία της κατάστασης δεν εξαρτάται από τον
        # τύπο του robot, αλλά από την κατάσταση του παιχνιδιού συνολικά.
        #
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),   # scalar output: V(s)
        )

        # ── 5. Weight initialization ──────────────────────────────────────────
        self._init_policy_weights()

    def _init_policy_weights(self):
        """
        Ειδική αρχικοποίηση για policy/value heads.

        Για τον Actor: μικρά αρχικά βάρη → η αρχική κατανομή
        είναι σχεδόν uniform (εξερεύνηση στην αρχή).

        Για τον Critic: κανονική He init.
        """
        for head in self.actor_heads.values():
            # Τελευταίο linear layer: πολύ μικρά βάρη
            last_linear = list(head.children())[-1]
            nn.init.orthogonal_(last_linear.weight, gain=0.01)
            nn.init.zeros_(last_linear.bias)

        last_critic = list(self.critic_head.children())[-1]
        nn.init.orthogonal_(last_critic.weight, gain=1.0)
        nn.init.zeros_(last_critic.bias)

    # ── Forward: training mode ─────────────────────────────────────────────────

    def forward(
        self,
        obs:     torch.Tensor,
        robot_types: List[int],
        hidden = None,
        scalars: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[int, torch.Tensor], torch.Tensor, object]:
        """
        Forward pass για training (sequence mode).

        Args:
            obs:         (batch, seq_len, 15, 20, 20)
            robot_types: list of robot types
            hidden:      memory state
            scalars:     (batch, seq_len, n_scalars) — step_norm, urgency

        Returns:
            logits_dict, value, hidden
        """
        batch, seq_len = obs.shape[:2]

        # ── CNN ───────────────────────────────────────────────────────────────
        obs_flat = obs.view(batch * seq_len, *obs.shape[2:])
        cnn_features = self.encoder(obs_flat)
        cnn_features = cnn_features.view(batch, seq_len, self.feature_dim)

        # ── Scalar features: προσθήκη στα CNN features ───────────────────────
        if scalars is not None and self.scalar_proj is not None:
            sc_flat  = scalars.view(batch * seq_len, -1)
            sc_proj  = self.scalar_proj(sc_flat)
            sc_proj  = sc_proj.view(batch, seq_len, self.feature_dim)
            # Addition: ενσωματώνει urgency/step info στα spatial features
            cnn_features = cnn_features + sc_proj

        # ── Memory: temporal context ──────────────────────────────────────────
        if self.memory_type == "lstm":
            mem_features, hidden = self.memory(cnn_features, hidden)
        elif self.memory_type == "transformer":
            if seq_len == 1:
                # Inference/rollout: step-by-step με context buffer.
                # hidden = accumulated buffer (batch, t, input_dim) ή None.
                # Ο Transformer κάνει attention σε όλο το παρελθόν.
                mem_features, hidden = self.memory.step(cnn_features, hidden)
            else:
                # Training (ppo_update με minibatch): full sequence forward.
                # Hidden state δεν χρησιμοποιείται — ο buffer γίνεται reset
                # ανά minibatch (simplified approach, ίδιο με LSTM).
                mem_features = self.memory(cnn_features)
                hidden = None
        else:  # "none"
            mem_features, hidden = self.memory(cnn_features, hidden)
        # mem_features: (batch, seq_len, hidden_dim)

        # ── Actor: logits ανά robot type ──────────────────────────────────────
        logits_dict = {}
        for rtype in robot_types:
            logits_dict[rtype] = self.actor_heads[str(rtype)](mem_features)
            # shape: (batch, seq_len, n_actions[rtype])

        # ── Critic: value ─────────────────────────────────────────────────────
        value = self.critic_head(mem_features)  # (batch, seq_len, 1)

        return logits_dict, value, hidden

    # ── Act: inference mode (ένα step τη φορά) ────────────────────────────────

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        robots_info: Dict[str, list],
        hidden = None,
        deterministic: bool = False,
    ) -> Tuple[Dict[str, str], Dict[str, float], torch.Tensor, object]:
        """
        Επιλέγει actions για όλα τα robots σε ΈΝΑ step (inference).

        Args:
            obs:          (14, 20, 20) — observation tensor (ένα frame)
            robots_info:  {uid: [type, col, row, energy, owner, ...]}
                          (φιλτραρισμένο μόνο για δικά μας robots)
            hidden:       τρέχουσα κατάσταση memory
            deterministic: True → greedy (argmax), False → sample

        Returns:
            actions:   {uid: action_string}
            log_probs: {uid: log_prob} (για PPO)
            value:     scalar V(s)
            hidden:    νέα κατάσταση memory
        """
        # Προσθήκη batch και seq dimensions: (14,20,20) → (1,1,14,20,20)
        obs_t = obs.unsqueeze(0).unsqueeze(0)

        # CNN features
        cnn_feat = self.encoder(obs_t.squeeze(1)).unsqueeze(1)  # (1,1,256)

        # Memory
        if self.memory_type == "lstm":
            mem_feat, hidden = self.memory(cnn_feat, hidden)
        elif self.memory_type == "transformer":
            mem_feat = self.memory(cnn_feat)
            hidden = None
        else:
            mem_feat, hidden = self.memory(cnn_feat, hidden)

        # mem_feat: (1, 1, hidden_dim) → (1, hidden_dim)
        feat = mem_feat.squeeze(1)

        # Value
        value = self.critic_head(feat).squeeze()  # scalar

        actions   = {}
        log_probs = {}

        # Για κάθε robot: επιλογή action
        for uid, data in robots_info.items():
            rtype = data[0]
            head  = self.actor_heads[str(rtype)]
            logits = head(feat).squeeze(0)   # (n_actions,)

            if deterministic:
                action_idx = logits.argmax().item()
            else:
                # ── Categorical distribution ───────────────────────────────
                # Αντί να επιλέξουμε πάντα το argmax (greedy), δειγματίζουμε
                # από την κατανομή πιθανοτήτων. Αυτό εξασφαλίζει exploration:
                # ο agent δοκιμάζει και "λιγότερο πιθανές" actions.
                dist       = Categorical(logits=logits)
                a_sample   = dist.sample()
                log_probs[uid] = dist.log_prob(a_sample).item()
                action_idx = a_sample.item()

            actions[uid]   = ACTIONS_BY_TYPE[rtype][action_idx]

        return actions, log_probs, value, hidden

    # ── Βοηθητικές μέθοδοι ────────────────────────────────────────────────────

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rtype: int,
        hidden = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, object]:
        """
        Χρησιμοποιείται στο PPO update step.

        Για δεδομένα obs+actions που μαζεύτηκαν κατά τα rollouts,
        υπολογίζει:
          - log_prob της action (για PPO ratio)
          - entropy της κατανομής (για exploration bonus)
          - value V(s) (για advantage calculation)

        Args:
            obs:     (batch, seq_len, 14, 20, 20)
            actions: (batch, seq_len) — integer indices
            rtype:   τύπος robot
            hidden:  memory state

        Returns:
            log_probs: (batch, seq_len)
            entropy:   (batch, seq_len) — υψηλό entropy = περισσότερη εξερεύνηση
            value:     (batch, seq_len)
            hidden:    νέο hidden state
        """
        logits_dict, value, hidden = self.forward(obs, [rtype], hidden)
        logits = logits_dict[rtype]  # (batch, seq_len, n_actions)

        # ── Entropy ────────────────────────────────────────────────────────
        # H(π) = -Σ π(a|s) * log π(a|s)
        # Μεγάλο entropy → ο agent δεν είναι "σίγουρος" → εξερεύνηση
        # Μικρό entropy → ο agent ξέρει τι θέλει → εκμετάλλευση
        # Στο PPO προσθέτουμε entropy bonus για να ενθαρρύνουμε εξερεύνηση.
        dist      = Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy   = dist.entropy()

        return log_probs, entropy, value.squeeze(-1), hidden

    def init_hidden(self, batch_size: int, device: torch.device):
        """Αρχικοποίηση memory state (αρχή episode)."""
        return self.memory.init_hidden(batch_size, device)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self):
        total = self.count_parameters()
        enc   = self.encoder.count_parameters()
        mem   = self.memory.count_parameters()
        act   = sum(h.count_parameters() if hasattr(h, 'count_parameters')
                    else sum(p.numel() for p in h.parameters())
                    for h in self.actor_heads.values())
        crit  = sum(p.numel() for p in self.critic_head.parameters())
        return (
            f"ActorCriticPolicy(\n"
            f"  encoder={self.encoder_size}  ({enc:,} params)\n"
            f"  memory={self.memory_type}    ({mem:,} params)\n"
            f"  actor_heads                  ({act:,} params)\n"
            f"  critic_head                  ({crit:,} params)\n"
            f"  ─────────────────────────────────────\n"
            f"  TOTAL                        ({total:,} params)\n"
            f")"
        )


# ── Registry: εύκολη δημιουργία από config ────────────────────────────────────

def build_policy(
    encoder_size: str = "medium",
    memory_type:  str = "lstm",
    feature_dim:  int = 256,
    hidden_dim:   int = 256,
    in_channels:  int = 15,
    n_scalars:    int = 2,
) -> ActorCriticPolicy:
    """
    Factory function: δημιουργεί την πλήρη Actor-Critic αρχιτεκτονική.

    Τα 3 experiments της εργασίας:
      build_policy("medium", "none")        → CNN only
      build_policy("medium", "lstm")        → CNN + LSTM
      build_policy("medium", "transformer") → CNN + Transformer
    """
    return ActorCriticPolicy(encoder_size, memory_type, feature_dim, hidden_dim,
                             n_scalars=n_scalars, in_channels=in_channels)