# 🤖 Maze Crawler — Deep Learning Project

**Σύγκριση CNN, RNN/Transformer & Deep Reinforcement Learning** σε ένα 1v1 παιχνίδι στρατηγικής (Kaggle Maze Crawler).

> ΠΜΣ Τεχνητής Νοημοσύνης, ΑΠΘ — Μάθημα: Βαθιά Μάθηση & Ανάλυση Πολυμεσικών Δεδομένων

---

## 📋 Περίληψη

Η εργασία συνδυάζει **και τα τρία θέματα** του μαθήματος σε ένα ενιαίο πρόβλημα: έναν agent που μαθαίνει να παίζει το [**Maze Crawler**](https://www.kaggle.com/competitions/maze-crawler) — ένα racing game σε λαβύρινθο που κινείται συνεχώς (scrolling) με fog of war.

| Θέμα | Ρόλος στον agent |
|------|------------------|
| **CNN** | "Μάτια" — αντίληψη του χώρου από το grid 20×20 |
| **RNN / Transformer** | "Μνήμη" — διατήρηση ιστορικού (fog of war) |
| **Deep RL (PPO)** | "Εγκέφαλος" — μάθηση στρατηγικής μέσω ανταμοιβής |

**Κεντρικό ερευνητικό ερώτημα:** *Βοηθά η temporal memory (LSTM/Transformer) σε αυτό το παιχνίδι;*

---

## 🎯 Κύριο Εύρημα

> **CNN-only > CNN+LSTM > CNN+Transformer**

| Αρχιτεκτονική | Παράμετροι | Peak WinRate vs heuristic_v1 |
|---------------|:---:|:---:|
| **CNN-only** 🥇 | 1.13M | **36%** |
| CNN + LSTM | 1.65M | 32% |
| CNN + Transformer | 2.18M | 28% |

**Συμπέρασμα:** Η μνήμη **δεν** βοήθησε. Η βέλτιστη στρατηγική είναι σχεδόν **Markovian** — η απόφαση εξαρτάται από το τρέχον state (αν μπορείς `JUMP_NORTH`, κάν' το), όχι από το παρελθόν. Η επιπλέον πολυπλοκότητα της μνήμης δυσκολεύει τη μάθηση χωρίς όφελος.

---

## 🧠 Αρχιτεκτονική

```
obs object (Kaggle)
      │
      ▼
┌─────────────────┐   Tensor (15, 20, 20) + 4 scalars
│  Observation    │   • 4 ch: τοίχοι N/E/S/W
│  Encoding       │   • 1 ch: fog of war
└────────┬────────┘   • 5 ch: robots (δικά/εχθρικά)
         │            • 4 ch: crystals / mines / nodes
         ▼            • 1 ch: danger gradient
┌─────────────────┐
│  CNN Encoder    │   4 conv blocks → feature vector 256
└────────┬────────┘
         │
         ▼
┌─────────────────┐   • NoMemory (passthrough)
│  Memory module  │   • LSTM (256 hidden units)
│  (3 variants)   │   • Transformer (4 heads, 2 layers, context 64)
└────────┬────────┘
         │
         ▼
┌─────────────────┐   Per-robot-type heads
│  Actor-Critic   │   (Factory / Scout / Worker / Miner)
└─────────────────┘
```

---

## ⚙️ Μεθοδολογία Εκπαίδευσης

- **Αλγόριθμος:** PPO (clipped surrogate + GAE), update κάθε 256 steps
- **Curriculum Learning:** `idle → heuristic_v2 → heuristic_v1` (σταδιακή δυσκολία)
- **Reward Shaping:** dense reward (survival, north progress, jump bonus, energy/crystals, danger penalty, build bonuses)
- **Μετρική:** Rolling WinRate (50 episodes) — *το PPO loss δεν είναι αξιόπιστος δείκτης στο RL*
- **20+ training runs** στο Nefeli A100 cluster (SLURM)

### Επιπλέον πειράματα

- **Behavioral Cloning:** εκπαιδεύσαμε τα μοντέλα να **μιμηθούν** έναν rule-based BFS agent (imitation learning, AlphaGo-style). Η κατάταξη CNN > LSTM > Transformer επιβεβαιώθηκε **και** στο BC paradigm.
- **Rule-based Baseline (BFS):** agent με BFS pathfinding (χωρίς ML) κέρδισε round-robin tournament (70%) — επιβεβαιώνοντας ότι σε σχεδόν-Markovian προβλήματα οι αλγοριθμικές προσεγγίσεις είναι δύσκολο να ξεπεραστούν.

---

## 📁 Δομή Repository

```
maze_crawler/
├── env/                    # Observation encoding & game helpers
│   ├── observation.py      #   obs object → tensor (15, 20, 20)
│   └── helpers.py
├── models/                 # Νευρωνικά δίκτυα
│   ├── encoder.py          #   CNN encoder
│   ├── memory.py           #   NoMemory / LSTM / Transformer
│   └── policy.py           #   Actor-Critic (per-robot-type heads)
├── training/
│   ├── train.py            #   PPO training loop
│   ├── pretrain_bc.py      #   Behavioral Cloning
│   ├── collect_demos.py    #   Συλλογή demonstrations από BFS
│   ├── tournament_*.py     #   Round-robin tournaments
│   └── configs/            #   YAML configs ανά πείραμα
├── kaggle_submission/      # Self-contained agents για Kaggle
├── nefeli/                 # SLURM scripts για το A100 cluster
├── notebooks/              # Εξερεύνηση & visualizations
├── results/                # Trained models (.pt) & figures (.png)
├── log_from_nefeli/        # Training logs
├── evaluate.py             # Αξιολόγηση checkpoints
├── JOURNAL.md              # Πειραματικό ημερολόγιο
└── ΠΑΙΧΝΙΔΙ_ΚΑΝΟΝΕΣ.md     # Πλήρεις κανόνες παιχνιδιού
```

---

## 🚀 Εκτέλεση

```bash
# Setup
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Training (ένα μοντέλο)
python training/train.py --config training/configs/cnn_only.yaml

# Αξιολόγηση vs όλους τους αντιπάλους
python evaluate.py --checkpoints results/final_cnn_only.pt \
    --opponents idle heuristic_v1 heuristic_v2

# Behavioral Cloning (BFS teacher → CNN student)
python training/collect_demos.py --n_games 400 --out data/demos_bfs.pkl
python training/pretrain_bc.py --demos data/demos_bfs.pkl --memory none --out results/bc_cnn.pt

# Tournament rule-based agents
python training/tournament_advanced.py
```

---

## 🔬 Περιορισμοί & Μελλοντική Δουλειά

- Τα episodes ήταν σύντομα (~25 γύροι) → ο agent δεν έμαθε late-game δυναμικές
- Εκπαίδευση μόνο εναντίον hand-crafted heuristics, όχι self-play
- **Μελλοντικά:** self-play, εκπαίδευση εναντίον της κατανομής αντιπάλων του Kaggle, reward για μακρά επιβίωση

---

## 🛠️ Tech Stack

`PyTorch` · `kaggle-environments` · `NumPy` · `Matplotlib` · `TensorBoard` · `SLURM` (Nefeli A100)