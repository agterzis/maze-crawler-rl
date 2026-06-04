"""
models/memory.py
================
Temporal Memory Modules — LSTM & Transformer

Αυτό είναι το ΘΕΜΑ 2 της εργασίας: Deep RNNs / Transformers.

Γιατί χρειαζόμαστε "μνήμη" στο Maze Crawler;
────────────────────────────────────────────
Το CNN μας δίνει μια "στιγμιαία" εικόνα — τι βλέπουμε ΤΩΡΑ.
Αλλά για καλές αποφάσεις, χρειαζόμαστε και ΙΣΤΟΡΙΚΟ:

  - "Πριν 10 steps είδα έναν εχθρό εκεί — μάλλον είναι ακόμα εκεί"
  - "Έχω ήδη εξερευνήσει τα δυτικά — καλύτερα να πάω ανατολικά"
  - "Το factory μου κινδυνεύει από το scroll — πρέπει να επιταχύνω"

Το fog of war κάνει αυτό ακόμα πιο σημαντικό: ό,τι βγαίνει από
το οπτικό πεδίο "ξεχνιέται" από το obs — αλλά όχι από το LSTM/Transformer.

Σύνδεση με τον CNN:
  CNN output:  (batch, feature_dim=256)   ← "τι βλέπω τώρα"
  LSTM input:  sequence of CNN outputs    ← "τι έβλεπα τα τελευταία Τ steps"
  LSTM output: (batch, hidden_dim=256)    ← "τι θυμάμαι"

Αρχεία:
  - LSTMMemory:        Θέμα 2α — Recurrent Neural Networks
  - TransformerMemory: Θέμα 2β — Transformers (για σύγκριση)
  - NoMemory:          Baseline χωρίς μνήμη (CNN-only)
"""

import math
import torch
import torch.nn as nn
from typing import Optional, Tuple


# ══════════════════════════════════════════════════════════════════════════════
# ΜΕΡΟΣ Α — LSTM (Long Short-Term Memory)
# ══════════════════════════════════════════════════════════════════════════════
#
# Το πρόβλημα με τα απλά RNNs (Vanilla RNN):
# ────────────────────────────────────────────
# Ένα απλό RNN έχει hidden state h_t = tanh(W_h · h_{t-1} + W_x · x_t)
# Το πρόβλημα: όταν τα gradients περνούν πίσω στο χρόνο (backpropagation
# through time), πολλαπλασιάζονται επανειλημμένα με τα ίδια βάρη.
# Αν τα βάρη < 1: gradients → 0 (vanishing gradients → ξεχνάει το παρελθόν)
# Αν τα βάρη > 1: gradients → ∞ (exploding gradients → αστάθεια)
#
# Η λύση: LSTM (Hochreiter & Schmidhuber, 1997)
# ──────────────────────────────────────────────
# Το LSTM εισάγει δύο καταστάσεις:
#   h_t: hidden state  — βραχυπρόθεσμη μνήμη (τι "σκέφτεται" τώρα)
#   c_t: cell state    — μακροπρόθεσμη μνήμη (τι "θυμάται" σε βάθος)
#
# Και τρεις "πύλες" (gates) που ελέγχουν τη ροή πληροφορίας:
#
#   🔴 Forget Gate:  f_t = σ(W_f · [h_{t-1}, x_t] + b_f)
#      "Τι να ξεχάσω από το παρελθόν;"
#      Τιμές κοντά στο 0 = ξέχνα, κοντά στο 1 = κράτα
#
#   🟢 Input Gate:   i_t = σ(W_i · [h_{t-1}, x_t] + b_i)
#      "Τι νέο να αποθηκεύσω στη μνήμη;"
#
#   🔵 Output Gate:  o_t = σ(W_o · [h_{t-1}, x_t] + b_o)
#      "Τι να "εκτυπώσω" ως hidden state αυτή τη στιγμή;"
#
#   Cell update:     c_t = f_t ⊙ c_{t-1} + i_t ⊙ tanh(W_c · [h_{t-1}, x_t])
#   Hidden update:   h_t = o_t ⊙ tanh(c_t)
#
# Το κλειδί: το cell state c_t έχει "αρτηρία" χωρίς πολλαπλασιασμούς →
# τα gradients μπορούν να ρέουν ελεύθερα μέσα από πολλά time steps.


class LSTMMemory(nn.Module):
    """
    LSTM-based temporal memory module.

    Παίρνει μια ακολουθία από CNN features και επιστρέφει
    "εμπλουτισμένα" features που ενσωματώνουν το ιστορικό.

    Κατά το training: επεξεργάζεται ολόκληρες ακολουθίες (sequence mode)
    Κατά το inference: ένα βήμα τη φορά, διατηρώντας το hidden state

    Args:
        input_dim:  μέγεθος CNN feature vector (= feature_dim του encoder)
        hidden_dim: μέγεθος hidden state (= output size)
        num_layers: πόσα stacked LSTM layers (1 = απλό, 2+ = deep LSTM)
        dropout:    dropout rate μεταξύ layers (μόνο αν num_layers > 1)
    """

    def __init__(
        self,
        input_dim:  int = 256,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout:    float = 0.0,
    ):
        super().__init__()

        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # ── nn.LSTM: η built-in PyTorch υλοποίηση ────────────────────────────
        #
        # Παράμετροι:
        #   input_size:   μέγεθος x_t (= feature_dim από CNN)
        #   hidden_size:  μέγεθος h_t και c_t
        #   num_layers:   πόσα LSTM layers (stacked)
        #   batch_first:  True → input shape: (batch, seq_len, input_size)
        #                 False → input shape: (seq_len, batch, input_size)
        #                 Χρησιμοποιούμε batch_first=True για συνέπεια
        #   dropout:      dropout μεταξύ layers (εκτός από το τελευταίο)
        #
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Layer Normalization στον output: σταθεροποιεί τις τιμές
        # (παρόμοιο ρόλο με BatchNorm, αλλά κατάλληλο για sequences)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass σε sequence mode (για training).

        Args:
            x:      CNN features, shape (batch, seq_len, input_dim)
            hidden: (h_0, c_0) tuple — αρχική κατάσταση LSTM
                    None = αρχικοποίηση με μηδενικά (αρχή episode)

        Returns:
            output: (batch, seq_len, hidden_dim) — output για κάθε step
            hidden: (h_n, c_n) — τελική κατάσταση (για το επόμενο batch)
        """
        # Αν δεν δώσουμε hidden state, το PyTorch αρχικοποιεί με μηδενικά
        output, hidden = self.lstm(x, hidden)

        # Layer norm για σταθερότητα
        output = self.layer_norm(output)

        return output, hidden

    def step(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass ένα βήμα τη φορά (για inference/rollout).

        Αντί για ακολουθία, δέχεται ένα μόνο feature vector.

        Args:
            x:      CNN features, shape (batch, input_dim)
            hidden: (h, c) tuple από το προηγούμενο step

        Returns:
            out:    (batch, hidden_dim) — output για αυτό το step
            hidden: (h, c) — νέα κατάσταση για το επόμενο step
        """
        # Προσθέτουμε seq_len=1 dimension: (batch, input_dim) → (batch, 1, input_dim)
        x = x.unsqueeze(1)
        output, hidden = self.lstm(x, hidden)

        # Αφαιρούμε seq_len=1: (batch, 1, hidden_dim) → (batch, hidden_dim)
        output = output.squeeze(1)
        output = self.layer_norm(output)

        return output, hidden

    def init_hidden(self, batch_size: int, device: torch.device):
        """
        Αρχικοποιεί το hidden state με μηδενικά.
        Καλείται στην αρχή κάθε νέου episode.

        Returns:
            (h_0, c_0): tuple of zeros, shape (num_layers, batch, hidden_dim)
        """
        h = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        return (h, c)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ══════════════════════════════════════════════════════════════════════════════
# ΜΕΡΟΣ Β — Transformer
# ══════════════════════════════════════════════════════════════════════════════
#
# Το Transformer (Vaswani et al., 2017 — "Attention Is All You Need")
# ────────────────────────────────────────────────────────────────────
# Αντί για recurrent connections, το Transformer χρησιμοποιεί
# SELF-ATTENTION: κάθε position της ακολουθίας "κοιτάζει" ΟΛΕΣ τις
# προηγούμενες positions και αποφασίζει πόση "προσοχή" να δώσει σε
# κάθε μία.
#
# Πλεονεκτήματα vs LSTM:
#   ✅ Παράλληλος υπολογισμός (δεν υπάρχει sequential dependency)
#   ✅ Μαθαίνει long-range dependencies ευκολότερα
#   ✅ Interpretable: μπορούμε να δούμε τι "προσέχει"
#
# Μειονεκτήματα vs LSTM:
#   ❌ O(T²) complexity (για ακολουθία μήκους T) vs O(T) για LSTM
#   ❌ Χρειάζεται positional encoding (δεν έχει εγγενή αίσθηση σειράς)
#   ❌ Δεν είναι φυσικά "stateful" — χρειάζεται window of history
#
# Self-Attention (απλοποιημένα):
# ─────────────────────────────
# Για κάθε position t, υπολογίζουμε:
#   Query Q_t = W_Q · h_t    ("τι ψάχνω;")
#   Key   K_i = W_K · h_i    ("τι έχω;") για κάθε i <= t
#   Value V_i = W_V · h_i    ("τι δίνω αν με επιλέξεις;")
#
#   Attention score: a_{t,i} = softmax(Q_t · K_i / √d_k)
#   Output:          y_t = Σ_i a_{t,i} · V_i
#
# Multi-Head Attention: τρέχουμε H παράλληλα attention "heads",
# ο καθένας μαθαίνει διαφορετικές σχέσεις, και concatenate.
#
# Causal Masking: στο RL δεν θέλουμε να "κοιτάμε το μέλλον".
# Χρησιμοποιούμε mask που επιτρέπει μόνο attention σε t' <= t.


class PositionalEncoding(nn.Module):
    """
    Positional Encoding για Transformer.

    Το Transformer δεν έχει εγγενή αίσθηση σειράς (σε αντίθεση με LSTM).
    Προσθέτουμε ένα sinusoidal signal για να "πει" στο μοντέλο
    ποιο step είναι ποιο.

    Ιδέα (Vaswani et al.):
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Χρησιμοποιούμε διαφορετικές συχνότητες για κάθε διάσταση,
    ώστε κάθε position να έχει μοναδική "υπογραφή".
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Υπολογισμός sinusoidal encodings (δεν εκπαιδεύονται — είναι fixed)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)  # ζυγές διαστάσεις: sin
        pe[:, 1::2] = torch.cos(position * div_term)  # μονές διαστάσεις: cos

        # Αποθηκεύουμε ως buffer (δεν ενημερώνεται από optimizer)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, d_model)"""
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerMemory(nn.Module):
    """
    Transformer-based temporal memory module.

    Χρησιμοποιεί causal self-attention: κάθε step μπορεί να δει
    μόνο το παρόν και το παρελθόν (όχι το μέλλον).

    Args:
        input_dim:   μέγεθος CNN feature vector
        hidden_dim:  εσωτερικό μέγεθος Transformer (d_model)
        num_heads:   αριθμός attention heads (hidden_dim % num_heads == 0)
        num_layers:  αριθμός stacked Transformer layers
        ffn_dim:     μέγεθος Feed-Forward Network εντός κάθε layer
        dropout:     dropout rate
        max_seq_len: μέγιστο μήκος ακολουθίας (για positional encoding)
    """

    def __init__(
        self,
        input_dim:   int = 256,
        hidden_dim:  int = 256,
        num_heads:   int = 4,
        num_layers:  int = 2,
        ffn_dim:     int = 512,
        dropout:     float = 0.1,
        max_seq_len: int = 512,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        # Αν input_dim != hidden_dim, χρειαζόμαστε linear projection
        # (ο Transformer θέλει σταθερό d_model σε όλα τα layers)
        if input_dim != hidden_dim:
            self.input_proj = nn.Linear(input_dim, hidden_dim)
        else:
            self.input_proj = nn.Identity()

        # Positional Encoding: προσθέτει αίσθηση σειράς
        self.pos_encoding = PositionalEncoding(hidden_dim, max_seq_len, dropout)

        # ── TransformerEncoderLayer: ένα layer του Transformer ────────────────
        #
        # Κάθε layer περιέχει:
        #   1. Multi-Head Self-Attention
        #   2. Add & Norm (residual connection + LayerNorm)
        #   3. Feed-Forward Network (2 linear layers με ReLU)
        #   4. Add & Norm
        #
        # Residual connections: h_out = LayerNorm(h_in + Attention(h_in))
        # Αυτό επιτρέπει βαθύτερα δίκτυα χωρίς vanishing gradients.
        #
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,       # πόσα attention heads
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,      # (batch, seq, features) αντί (seq, batch, features)
            norm_first=True,       # Pre-LN: σταθερότερο training
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.layer_norm = nn.LayerNorm(hidden_dim)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Δημιουργεί causal mask: position i μπορεί να δει μόνο j <= i.

        Η mask είναι upper triangular matrix με -inf πάνω από τη διαγώνιο.
        Το softmax μετατρέπει το -inf σε 0 → μηδενική attention στο μέλλον.

        Returns:
            mask: (seq_len, seq_len), True όπου πρέπει να "κλείσει" η attention
        """
        # torch.ones με True πάνω από τη διαγώνιο (μέλλον = True = masked)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass σε sequence mode (για training).

        Args:
            x: CNN features, shape (batch, seq_len, input_dim)

        Returns:
            output: (batch, seq_len, hidden_dim)
        """
        # 1. Linear projection αν χρειάζεται
        x = self.input_proj(x)

        # 2. Positional encoding: προσθέτουμε πληροφορία σειράς
        x = self.pos_encoding(x)

        # 3. Causal mask: αποτρέπει attention στο μέλλον
        seq_len = x.size(1)
        mask = self._causal_mask(seq_len, x.device)

        # 4. Transformer layers (με causal mask)
        output = self.transformer(x, mask=mask)

        output = self.layer_norm(output)
        return output

    # ── Inference helpers (ίδιο interface με LSTMMemory) ─────────────────────

    def init_hidden(self, batch_size: int, device: torch.device):
        """
        Αρχικοποίηση context buffer για αρχή episode.

        Ο Transformer δεν έχει hidden state (h, c) όπως το LSTM.
        Αντίθετα, διατηρεί ένα growing buffer από παλιά CNN features.
        None = κενό context (αρχή episode).

        Γιατί buffer και όχι vector;
        Το LSTM "συμπυκνώνει" το παρελθόν σε ένα σταθερό vector.
        Ο Transformer "θυμάται" τα ΙΔΙΑτα παλιά features και κάνει
        attention απευθείας πάνω τους — γι' αυτό χρειάζεται τον buffer.
        """
        return None  # θα γεμίσει σταδιακά στο πρώτο step

    def step(self, x: torch.Tensor, context=None):
        """
        Single-step inference με accumulated context buffer.

        Σε κάθε step:
          1. Προσθέτουμε το νέο feature x στον context buffer
          2. Τρέχουμε τον Transformer σε ΟΛΟ τον buffer (με causal mask)
          3. Επιστρέφουμε το ΤΕΛΕΥΤΑΙΟ output (= τρέχον step) + updated buffer

        Έτσι ο Transformer κάνει attention σε όλο το παρελθόν:
          Step 1: context = [x1]            → output = f(x1)
          Step 2: context = [x1, x2]        → output = f(x1, x2)[last]
          Step 3: context = [x1, x2, x3]    → output = f(x1, x2, x3)[last]

        Για memory efficiency: κρατάμε μόνο τα τελευταία MAX_CONTEXT steps.
        Η causal mask εξασφαλίζει ότι step t βλέπει μόνο steps 1..t (όχι μέλλον).

        Args:
            x:       (batch, 1, input_dim) — CNN features τρέχοντος step
            context: (batch, t, input_dim) ή None — buffer παλιών features

        Returns:
            output:  (batch, 1, hidden_dim)
            context: (batch, t+1, input_dim) — ενημερωμένος buffer
        """
        MAX_CONTEXT = 64  # sliding window — αρκεί για fog-of-war context

        if context is None:
            context = x
        else:
            context = torch.cat([context, x], dim=1)
            if context.size(1) > MAX_CONTEXT:
                context = context[:, -MAX_CONTEXT:, :]  # κράτα τα πιο πρόσφατα

        output = self.forward(context)          # (batch, t+1, hidden_dim)
        return output[:, -1:, :], context       # τελευταίο output + updated buffer

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ══════════════════════════════════════════════════════════════════════════════
# ΜΕΡΟΣ Γ — NoMemory (baseline χωρίς μνήμη)
# ══════════════════════════════════════════════════════════════════════════════
#
# Αυτό είναι το baseline: CNN μόνο, χωρίς temporal context.
# Χρησιμοποιείται για σύγκριση: πόσο καλύτερος γίνεται ο agent
# με την προσθήκη LSTM ή Transformer;


class NoMemory(nn.Module):
    """
    Identity module: δεν κάνει τίποτα, απλά περνάει τα features.
    Χρησιμοποιείται στο CNN-only experiment (χωρίς temporal memory).
    """

    def __init__(self, input_dim: int = 256, **kwargs):
        super().__init__()
        self.hidden_dim = input_dim
        # Μόνο LayerNorm — κανένα recurrent/attention mechanism
        self.norm = nn.LayerNorm(input_dim)

    def forward(self, x: torch.Tensor, hidden=None):
        """x: (batch, seq_len, input_dim) → (batch, seq_len, input_dim)"""
        return self.norm(x), hidden

    def step(self, x: torch.Tensor, hidden=None):
        """x: (batch, input_dim) → (batch, input_dim)"""
        return self.norm(x), None

    def init_hidden(self, batch_size: int, device: torch.device):
        return None

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Registry ──────────────────────────────────────────────────────────────────

MEMORY_REGISTRY = {
    "none":        NoMemory,
    "lstm":        LSTMMemory,
    "transformer": TransformerMemory,
}


def build_memory(memory_type: str = "lstm", input_dim: int = 256, **kwargs) -> nn.Module:
    """
    Factory function: δημιουργεί το memory module.

    Args:
        memory_type: "none" | "lstm" | "transformer"
        input_dim:   input feature size (= CNN output size)
        **kwargs:    επιπλέον παράμετροι για τον κάθε τύπο

    Returns:
        Ένα memory module με κοινό interface
    """
    if memory_type not in MEMORY_REGISTRY:
        raise ValueError(f"Άγνωστο memory type '{memory_type}'. "
                         f"Επιλογές: {list(MEMORY_REGISTRY)}")
    return MEMORY_REGISTRY[memory_type](input_dim=input_dim, **kwargs)