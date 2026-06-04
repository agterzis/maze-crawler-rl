# Project Journal — Maze Crawler Deep RL

Αρχείο σημειώσεων: καταγράφει αποφάσεις, λάθη, διορθώσεις και σκέψεις
καθώς εξελίσσεται το project. Ιδανικό για αναφορά και παρουσίαση.

---

## 2026-05-11 — Εκκίνηση project

**Τι κάναμε:**
- Διάβασμα εκφώνησης εργασίας (3 θέματα: CNN, RNN/Transformer, Deep RL)
- Διάβασμα Kaggle competition: Maze Crawler (1v1 strategy, fog of war, scrolling maze)
- Απόφαση: ένα combined project που καλύπτει και τα 3 θέματα μέσω του competition
- Ανάλυση 10 screenshots από πραγματικό match στο Kaggle leaderboard

**Αποφάσεις αρχιτεκτονικής:**
- CNN backbone για spatial encoding του 20×20 maze grid (Θέμα 1)
- LSTM / Transformer για temporal memory — fog of war αφορά ιστορικό (Θέμα 2)
- PPO για RL training (Θέμα 3)
- Τρία παράλληλα experiments: CNN-only, CNN+LSTM, CNN+Transformer

**Τι φτιάξαμε:**
- Project structure (env/, models/, training/, nefeli/, notebooks/, results/)
- `requirements.txt`, virtual environment
- `env/helpers.py`: wall_at, has_road, my_factory, nearest_crystal, κλπ
  - Βάση: getting-started notebook από Kaggle, με επιπλέον documentation

---

## 2026-05-11 — Observation Encoding (v1)

**Τι φτιάξαμε:**
- `env/observation.py`: obs → tensor (14, 20, 20)
- `notebooks/01_environment.ipynb`: εξερεύνηση του παιχνιδιού, visualization
- `notebooks/02_observation.ipynb`: visualization όλων των 14 channels

**Channels v1:**
```
0-3:  Wall N/E/S/W (binary)
4:    Fog of War
5:    Own Factory (normalized energy)
6:    Own Scouts
7:    Own Workers
8:    Own Miners
9:    Enemy Robots
10:   Crystals (normalized energy)
11:   Own Mines
12:   Enemy Mines
13:   Mining Nodes
```

---

## 2026-05-12 — Neural Network Architecture

**Τι φτιάξαμε:**
- `models/encoder.py`: CNN backbone
  - 4 convolutional layers με BatchNorm + ReLU
  - Strided convolutions για downsampling: 20×20 → 10×10 → 5×5
  - Output: feature vector (256,)
  - 3 εκδόσεις: Small (444K), Medium (953K), Large (2.1M params)

- `models/memory.py`: Temporal memory
  - `LSTMMemory`: hidden + cell state, gates (forget/input/output)
  - `TransformerMemory`: multi-head attention, positional encoding, causal mask
  - `NoMemory`: baseline χωρίς μνήμη
  - Κοινό interface: forward() για training, step() για inference

- `models/policy.py`: Actor-Critic
  - Actor heads ανά τύπο robot (Factory:12, Scout:9, Worker:17, Miner:10 actions)
  - Critic head: V(s) scalar
  - `evaluate_actions()`: για PPO update (log_probs, entropy, value)
  - 3 configs: CNN-only (1.1M), CNN+LSTM (1.65M), CNN+Transformer (2.2M params)

---

## 2026-05-13 — Κρίσιμες Διορθώσεις (observation v2)

**Τι βρήκαμε λάθος:**

### Λάθος 1: Έλλειψη scroll urgency — ΚΡΙΣΙΜΟ
Ο agent δεν ήξερε πόσο γρήγορα ανεβαίνει το south boundary.
Στο step 50 και step 390 έβλεπε την ίδια εικόνα, αλλά η σωστή
απόφαση είναι εντελώς διαφορετική.
→ Προσθήκη scalar features: step_norm + scroll_urgency

### Λάθος 2: Χωρίς spatial danger gradient
Τα κελιά κοντά στο south boundary είναι πολύ πιο επικίνδυνα.
Ο agent έπρεπε να ξέρει spatially πού είναι ο κίνδυνος.
→ Προσθήκη channel 14: danger gradient (0=νότιο, 1=βόρειο)

### Λάθος 3: Factory energy normalization
MAX_ENERGY[FACTORY] = 2000 αλλά factory δεν έχει cap.
Χρήση log normalization για να χειριστούμε μεγάλες τιμές.

**Channels v2 (15 channels):**
```
0-3:  Wall N/E/S/W
4:    Fog of War
5:    Own Factory (log-normalized energy)
6:    Own Scouts
7:    Own Workers
8:    Own Miners
9:    Enemy Robots
10:   Crystals
11:   Own Mines
12:   Enemy Mines
13:   Mining Nodes
14:   Danger Gradient (0=νότιο/επικίνδυνο, 1=βόρειο/ασφαλές)  ← ΝΕΟ
+ 2 scalar features: [step_norm, scroll_urgency]              ← ΝΕΟ
```

**Αρχιτεκτονική policy update:**
- CNN input: 14→15 channels
- Scalar features συνενώνονται (concatenate) μετά το CNN, πριν το Memory

---

## Αποφάσεις Training (σχεδιασμός — δεν έχει τρέξει ακόμα)

**Opponent curriculum:**
```
Φάση 1: vs random          → βασική επιβίωση
Φάση 2: vs heuristic v1    → καλύτερη κίνηση
Φάση 3: vs heuristic v2    → resource collection
Φάση 4: self-play          → γενίκευση
```

**Imitation Learning pre-training:**
- Καταγραφή (obs, action) pairs από heuristic v2 agent
- Pre-train policy με supervised learning (behavior cloning)
- Fine-tune με PPO
- Λόγος: πολύ γρηγορότερη εκμάθηση vs random initialization

**Nefeli experiments (παράλληλα σε A100/H100):**
```
exp_cnn:          CNN + NoMemory + PPO
exp_lstm:         CNN + LSTM + PPO
exp_transformer:  CNN + Transformer + PPO
```

---

## 2026-05-13 — Observation v2 & Policy update (υλοποίηση διορθώσεων)

**Αλλαγές στο `env/observation.py`:**
- N_CHANNELS: 14 → 15 (+danger gradient channel)
- Προσθήκη `current_step` parameter
- Log normalization για factory energy (αντί linear min)
- Channel 14: danger gradient, 0.0 (south/κίνδυνος) → 1.0 (north/ασφαλές)
- Νέα επιστροφή: `(grid, scalars)` αντί μόνο grid
- Scalars: [step_norm, scroll_urgency] — global temporal info

**Αλλαγές στο `models/encoder.py`:**
- `in_channels` παράμετρος (default: 15)

**Αλλαγές στο `models/policy.py`:**
- `n_scalars`, `in_channels` παράμετροι
- `scalar_proj`: Linear(2→256) + ReLU, addition με CNN features
- `forward()` δέχεται `scalars` argument

**Σημείωση για log normalization:**
Factory energy=5000 → 1.121 > 1.0 — εκούσιο. Δεν θέλουμε hard clip.
Το δίκτυο μαθαίνει να χειρίζεται τιμές > 1, και κρατάει πληροφορία.

---

## 2026-05-13 — Training Configs + SLURM Scripts

**Τι φτιάξαμε:**

### `training/configs/` — Τρία YAML configs για τα τρία experiments

| Config | encoder | memory | timesteps | lr | n_steps |
|--------|---------|--------|-----------|-----|---------|
| `cnn_only.yaml` | medium | none | 500K | 3e-4 | 256 |
| `cnn_lstm.yaml` | medium | lstm | 1M | 2.5e-4 | 512 |
| `cnn_transformer.yaml` | medium | transformer | 1M | 2e-4 | 32 (batch) |

**Αποφάσεις:**
- CNN-only: 500K steps (βασική baseline, γρηγορότερη σύγκλιση)
- CNN+LSTM/Transformer: 1M steps (χρειάζονται περισσότερη εμπειρία)
- Μικρότερο lr για μοντέλα με μνήμη (recurrent connections πιο ευαίσθητα)
- entropy_coef=0.015 για CNN-only (χωρίς μνήμη → χρειάζεται περισσότερη εξερεύνηση)
- Transformer batch_size=32 (μικρότερο λόγω quadratic attention cost)
- Ίδιο curriculum και reward shaping και στα τρία για fair comparison

### `nefeli/` — SLURM Scripts για παράλληλη εκτέλεση

- `job_cnn.slurm` — 8h, 32GB RAM, 1 GPU
- `job_lstm.slurm` — 16h, 32GB RAM, 1 GPU
- `job_transformer.slurm` — 24h, 48GB RAM, 1 GPU (βαρύτερο λόγω attention)
- `setup_nefeli.sh` — εγκατάσταση project (modules, venv, pip install)
- `submit_all.sh` — υποβολή και των τριών jobs ταυτόχρονα

**Σημείωση για Nefeli:**
Τα SLURM scripts χρησιμοποιούν `--partition=gpu` και `module load cuda/12.1.0`.
Ελέγξτε τα διαθέσιμα partitions/modules με `sinfo -s` και `module avail`.
Αλλάξτε `your-email@auth.gr` με το πραγματικό email σας.

---

## 2026-05-19 — Πρώτα Runs στη Nefeli & Κρίσιμα Bugs

**Runs: 17274 (CNN-only), 17275 (CNN+LSTM)**

Πρώτη εκτέλεση. Αποτέλεσμα: WinRate ≈ 0% για LSTM σε όλη την εκπαίδευση.
Το CNN-only έφτασε 0.64 vs idle (Phase 0) αλλά κόλλησε στο 0.10–0.20 vs heuristic_v1.

**Bugs που βρέθηκαν:**

### Bug 1 — Recurrent PPO Collapse (ΚΡΙΣΙΜΟ)
Στο `ppo_update()`, τα timesteps ανακατεύονταν τυχαία (random minibatch) και
κάθε step επεξεργαζόταν με `hidden=None`. Αυτό σήμαινε:
- Τα `old_log_probs` υπολογίστηκαν κατά rollout με συσσωρευμένο hidden state
- Τα `new_log_probs` υπολογίστηκαν χωρίς context (hidden=None)
- Το ratio `exp(new − old)` ήταν εντελώς λάθος → policy collapse

**Διόρθωση:** branching στο `ppo_update()` ανά `memory_type`:
- LSTM/Transformer: επεξεργασία ολόκληρων episodes σειριακά, `hidden=None` στην αρχή κάθε episode
- CNN-only: κλασικό random minibatch (αμετάβλητο)

### Bug 2 — Hidden State Updates N φορές ανά step
Στο rollout loop, κάθε robot καλούσε `policy(..., hidden, ...)` και ενημέρωνε
το `hidden`. Με N robots: N hidden updates ανά step.

**Διόρθωση:** snapshot `hidden_this_step = hidden` πριν το loop,
μόνο το Factory ενημερώνει το `hidden` μετά.

### Bug 3 — `val` αρχικοποίηση / λάθος robot
Το `val` (value estimate) δεν αρχικοποιούνταν (NameError αν δεν υπήρχαν robots)
και κρατούσε την τιμή του τελευταίου robot (όχι πάντα Factory).

**Διόρθωση:** `val = 0.0` πριν το loop, ανάθεση μόνο από Factory.

### Bug 4 — TransformerMemory: `init_hidden()` / `step()` έλλειπαν
Το Transformer job (17276) έπεσε με AttributeError.

**Διόρθωση:** προσθήκη `init_hidden()` και `step()` με context buffer (MAX_CONTEXT=64).

---

## 2026-05-21 — Observation v3 & Reward Shaping

**Runs: 17306 (CNN-only fixed), 17307 (LSTM fixed), 17308 (Transformer)**

Μετά τη διόρθωση των bugs, εντοπίστηκαν επιπλέον ελλείψεις στο observation:

### Ελλιπής πληροφορία: jump_cd και build_cd
Το game data format είναι `[type, col, row, energy, owner, move_cd, jump_cd, build_cd]`.
Τα `jump_cd` (cooldown για JUMP_NORTH) και `build_cd` δεν συμπεριλαμβάνονταν
στο observation. Ο agent δοκίμαζε JUMP_NORTH όταν ήταν σε cooldown — το game
το αγνοούσε σιωπηλά, αλλά ο agent έβλεπε "JUMP_NORTH → καμία αλλαγή", χωρίς
να καταλαβαίνει γιατί.

**Αλλαγή στο `env/observation.py`:**
- `N_SCALARS`: 2 → 4
- Νέα scalars: `[step_norm, scroll_urgency, factory_jump_cd_norm, factory_build_cd_norm]`

**Αλλαγή στο `training/train.py` — RewardShaper:**
- Προσθήκη `wall_removal_bonus = +0.03` για κάθε REMOVE_* action

**Αποτελέσματα (runs 17327/17328/17329):**
- CNN-only: peak WinRate 0.26 vs heuristic_v1 (αμετάβλητο)
- LSTM: peak 0.10 (max, ποτέ πάνω)
- Transformer: avg ep length 16.5 → 21.6 steps (+31%) — επιβιώνει περισσότερο

**Συμπέρασμα:** Το obs fix βοήθησε ελαφρά αλλά το κύριο πρόβλημα ήταν αλλού.

---

## 2026-05-22 — Ανάλυση Αποτυχίας & Curriculum Fix v2

**Διάγνωση:** το curriculum είχε λάθος σειρά δυσκολίας.
- `heuristic_v1` = pure racer (NORTH/JUMP_NORTH κάθε step) → **πολύ δύσκολος**
- `heuristic_v2` = χτίζει scouts πρώτα → **πιο αργός, ευκολότερος να νικηθεί**

Είχαμε βάλει το δυσκολότερο αντίπαλο στη θέση 2 ενώ ο ευκολότερος ήταν στη θέση 4.
Κανένα μοντέλο δεν πέρασε ποτέ το Phase 1 threshold (0.65) σε 500K–1M steps.

**Νέα αλλαγές στο `training/train.py`:**
- `jump_north_bonus = +0.10` όταν `row_delta ≥ 2` (επιτυχές JUMP_NORTH)
- Λογική: JUMP_NORTH κινείται 2–5 rows βόρεια — πρέπει να ξεχωρίζει από κανονικό NORTH

**Νέα αλλαγές configs:**
- `n_epochs` LSTM/Transformer: 4 → 2 (μείωση gradient steps ανά buffer: 80 → 40)
  - Λόγος: recurrent PPO κάνει 1 gradient step ανά episode → με avg_ep_len≈26
    και n_steps=512, τα 4 epochs = ~80 steps vs 16 για CNN-only. Πολύ ασύμμετρο.
- `entropy_coef` LSTM/Transformer: 0.01 → 0.015 (ίδιο με CNN-only, fair comparison)

**Curriculum v2:**
```
idle (0.70) → heuristic_v2 (0.55) → random (0.55) → heuristic_v1 (0.50) → heuristic_v2 (1.1)
```

**Αποτελέσματα (runs 17386/17387/17388):**

| Μοντέλο | Phase 1 (h_v2) | Phase 2 (random) peak | Avg ep len Ph2 |
|---------|---------------|----------------------|----------------|
| CNN-only | ~80 ep (~4K steps) ✓ | 0.34 | 41.5 steps |
| LSTM | ~220 ep (~5K steps) ✓ | 0.22 | 29.9 steps |
| Transformer | ~370 ep (~9K steps) ✓ | 0.22 | 30.6 steps |

**Κρίσιμη αλλαγή:** για πρώτη φορά, και τα 3 μοντέλα πέρασαν Phase 1!

**Evaluate.py (50 episodes, deterministic) — νέα checkpoints:**

| Μοντέλο | vs idle | vs h_v1 | vs h_v2 | vs random |
|---------|---------|---------|---------|-----------|
| CNN-only | 100% | 0% (21s) | 100% | 2% |
| LSTM | 100% | **14%** (43s) | 100% | **14%** |
| Transformer | 100% | 0% (35s) | 100% | 0% |

**Παράδοξο εύρημα:** το CNN-only *χειροτέρεψε* vs heuristic_v1 (10%→0%) ενώ το
LSTM βελτιώθηκε (6%→14%). Αιτία: ο `random` αντίπαλος δίδαξε το CNN-only να
υιοθετήσει passive/adaptive στρατηγική που αποτυγχάνει vs σταθερούς racers.
Το LSTM με τη μνήμη του μπόρεσε να γενικεύσει καλύτερα.

---

## 2026-05-27 — Ανάλυση Αποτελεσμάτων & Curriculum v3

**Evaluate.py (50 episodes, stochastic) — νέα checkpoints:**

| Μοντέλο | vs idle | vs h_v1 | vs h_v2 | vs random |
|---------|---------|---------|---------|-----------|
| CNN-only | 98% | 12% | 100% | 18% |
| LSTM | 100% | 8% | 98% | 14% |
| Transformer | 100% | 6% | 98% | 18% |

Σημείωση: η stochastic αξιολόγηση είναι πιο αντιπροσωπευτική — η εκπαίδευση
χρησιμοποίησε stochastic sampling. Το deterministic (argmax) μερικές φορές
βρίσκει τη *λανθασμένη* σταθερή στρατηγική.

**Κύριο εύρημα:** CNN-only > LSTM > Transformer σε WinRate vs heuristic_v1.
Η μνήμη δεν βοηθά σε αυτό το racing game με sparse reward. Αιτίες:
1. LSTM/Transformer "κλειδώνονται" σε στρατηγική από προηγούμενες φάσεις
2. Ο BPTT (episode-level) δημιουργεί πιο correlated gradient updates
3. Ο CNN-only έχει περισσότερη εξερεύνηση λόγω memoryless policy (κάθε step ανεξάρτητο)

**Curriculum v3 (τρέχει τώρα):**

Αφαίρεση `random` — ο Kaggle built-in "random" είναι υπερβολικά noisy ως αντίπαλος:
- Non-stationary behavior → δύσκολο να μάθει ο agent σταθερή στρατηγική
- Δίδαξε CNN-only να χάνει γρήγορα vs consistent racers (avg ep len: 42s→21s)

```
idle (0.70) → heuristic_v2 (0.55) → heuristic_v1 (1.1 — ως το τέλος)
```

**Επίσης:** CNN-only total_timesteps: 500K → 1M (fair comparison με LSTM/Transformer).

Με αυτό το curriculum, τα μοντέλα εκπαιδεύονται vs heuristic_v1 για ~950K steps
(αντί 0 steps στα αρχικά runs). Αναμένουμε σαφώς καλύτερες learning curves.

---

## 2026-05-29 — Αποτελέσματα Runs 17508/509/510 & Νέα Βελτίωση

### Runs 17508/509/510 — Curriculum v3, 1M steps

Αυτά ήταν τα πρώτα runs με το σωστό curriculum v3 (`idle→h_v2→h_v1`, χωρίς `random`)
και N_SCALARS=4 (jump_cd, build_cd). Τρέξαν 1M steps ο καθένας στο A100.

**Learning curves — Phase 2 (vs heuristic_v1):**

| Μοντέλο | Peak WinRate Phase 2 | Avg Episode Length | Trend |
|---------|---------------------|-------------------|-------|
| CNN-only (17508) | ~30% | 39.9 steps | **ανοδική** — δεν έχει κορεστεί |
| CNN + LSTM (17509) | ~20% | 29.4 steps | flat ~10-15% |
| CNN + Transformer (17510) | ~28% | 32.2 steps | flat ~8-12% |

**Evaluate.py (50 episodes, stochastic policy):**

| Μοντέλο | vs idle | vs h_v1 | vs h_v2 | vs random |
|---------|---------|---------|---------|-----------|
| CNN-only | 100% | **16%** | 100% | 16% |
| CNN + LSTM | 98% | 4% | 100% | 10% |
| CNN + Transformer | 100% | 2% | 98% | 10% |

**Κύριο εύρημα (επιβεβαίωση):** CNN-only > LSTM > Transformer vs heuristic_v1.
Η μνήμη δεν βοηθά — και μάλλον βλάπτει — σε αυτό το racing game. Αιτίες:

1. **Markovian optimal policy**: JUMP_NORTH όταν cd=0, αλλιώς NORTH.
   Δεν χρειάζεται να "θυμάσαι" το παρελθόν.
2. **BPTT correlated gradients**: recurrent models μαθαίνουν πιο αργά
   λόγω episode-level sequential processing vs CNN random minibatch.
3. **Overfitting σε προηγούμενες φάσεις**: LSTM/Transformer "κλειδώνουν"
   τη στρατηγική από Phase 0/1 που δεν είναι optimal vs h_v1.

Ωστόσο, η CNN-only learning curve **δεν είχε κορεστεί** — ανέβαινε ακόμα
στο 1M. Αυτό δείχνει ότι με περισσότερα steps θα μπορούσε να βελτιωθεί.

---

### Runs 17511/512/513 — Νέα Βελτίωση (τρέχουν τώρα)

**Αλλαγές:**

| Παράμετρος | Παλιά τιμή | Νέα τιμή | Αιτιολογία |
|-----------|-----------|---------|------------|
| `north_bonus` | 0.02 | **0.05** | Ισχυρότερο σήμα για βόρεια κίνηση |
| `jump_north_bonus` | 0.10 | **0.20** | Έμφαση στο JUMP_NORTH shortcut |
| `win_reward` | 5.0 | **10.0** | Νίκη = κυρίαρχος στόχος |
| `entropy_coef` | 0.015 (σταθερό) | **0.03→0.005** (decay) | Εξερεύνηση αρχικά, εκμετάλλευση αργότερα |
| CNN-only `total_timesteps` | 1M | **2M** | Η learning curve ανέβαινε ακόμα |

**Entropy scheduling (νέο feature στο train.py):**

```
entropy_coef(t) = entropy_coef_start + (entropy_coef_end - entropy_coef_start) * t/T
               = 0.03 → 0.005  (γραμμική μείωση)
```

- Φάση 0-1 (idle, h_v2): high entropy → τυχαία εξερεύνηση, μαθαίνει γρήγορα
- Φάση 2 (h_v1): χαμηλό entropy → "commit" στη βέλτιστη στρατηγική

**Αναμενόμενα αποτελέσματα:**
- CNN-only: με 2M steps και ισχυρότερο reward signal, στόχος 30-35% vs h_v1
- LSTM/Transformer: βελτίωση λόγω entropy decay (λιγότερο "χαμένες" actions αργότερα)

---

## Εκκρεμότητες

- [x] `training/train.py` — PPO loop ✓
- [x] `training/configs/*.yaml` — Experiment configurations (curriculum v3) ✓
- [x] `nefeli/job_*.slurm` — SLURM scripts ✓
- [x] `evaluate.py` — Αξιολόγηση checkpoints vs όλους τους αντιπάλους ✓
- [x] `plot_results.py` — Learning curves + evaluation bar charts ✓
- [x] `env/observation.py` — jump_cd, build_cd scalars (N_SCALARS=4) ✓
- [ ] `notebooks/03_results.ipynb` — Σύγκριση αποτελεσμάτων (μετά το τελικό training)
- [ ] `kaggle_submission/submission.py` — Τελικό agent για Kaggle submission
- [ ] `training/pretrain.py` — Imitation learning (εκτός scope τελικά)