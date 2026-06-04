"""
env/observation.py
==================
Μετατρέπει το raw `obs` object του Maze Crawler σε PyTorch tensor
κατάλληλο για είσοδο σε CNN, συν ένα scalar feature vector.

── v2 (2026-05-13): Διορθώσεις μετά από ανάλυση ──────────────────────────
  + Channel 14: Danger Gradient  (λείπε ο spatial κίνδυνος από south)
  + Scalar features: step_norm, scroll_urgency  (ο agent δεν ήξερε πόσο
    επείγει — στο step 50 vs step 390 η κατάσταση είναι πολύ διαφορετική)
  + Log normalization για factory energy  (δεν έχει cap, min() έκοβε
    πληροφορία για υψηλές τιμές)
── v3 (2026-05-21): Cooldown scalars ──────────────────────────────────────
  + Scalars 2,3: factory jump_cd και build_cd normalized
    Χωρίς αυτά ο agent δεν ξέρει πότε μπορεί να κάνει JUMP_NORTH —
    αποστέλλει JUMP_NORTH ενώ είναι σε cooldown, το παιχνίδι το αγνοεί
    σιωπηλά, και ο agent μπερδεύεται από το inconsistent feedback.
──────────────────────────────────────────────────────────────────────────

Έξοδος:
  grid:    torch.Tensor (15, 20, 20), float32  — spatial channels
  scalars: torch.Tensor (4,),         float32  — [step_norm, urgency,
                                                   jump_cd_norm, build_cd_norm]

Channels:
    0  — Wall North
    1  — Wall East
    2  — Wall South
    3  — Wall West
    4  — Fog of War          : 1=αόρατο, 0=γνωστό
    5  — Δικό μας Factory    : log-normalized energy
    6  — Δικοί μας Scouts    : log-normalized energy
    7  — Δικοί μας Workers   : log-normalized energy
    8  — Δικοί μας Miners    : log-normalized energy
    9  — Εχθρικά robots      : 1 όπου εχθρός
   10  — Crystals            : normalized energy (10-50 → 0-1)
   11  — Δικά μας Mines      : normalized energy (0-1000 → 0-1)
   12  — Εχθρικά Mines       : normalized energy
   13  — Mining Nodes        : binary
   14  — Danger Gradient     : 0=νότιο/επικίνδυνο, 1=βόρειο/ασφαλές

Scalars:
    0  — step_norm         : τρέχον step / max_steps (0→1)
    1  — scroll_urgency    : πόσο γρήγορο το scroll (0=αργό, 1=max)
    2  — factory_jump_cd   : jump cooldown remaining / max (0=έτοιμο, 1=μόλις χρησιμοποιήθηκε)
    3  — factory_build_cd  : build cooldown remaining / max (0=έτοιμο, 1=μόλις χρησιμοποιήθηκε)
"""

import math
import numpy as np
import torch

# ── Σταθερές ──────────────────────────────────────────────────────────────────

N_CHANNELS  = 15   # +1 από v1 (danger gradient)
N_SCALARS   = 4    # step_norm, scroll_urgency, factory_jump_cd, factory_build_cd
GRID_H = 20
GRID_W = 20

# Τύποι robots
FACTORY, SCOUT, WORKER, MINER = 0, 1, 2, 3

# Για log normalization: log(1 + energy) / log(1 + LOG_ENERGY_SCALE)
# Αυτό δίνει τιμές κοντά στο 1 για "τυπικά" επίπεδα ενέργειας,
# χωρίς να κόβει τελείως τιμές > scale (μόνο τις συμπιέζει).
LOG_ENERGY_SCALE = {
    FACTORY: 2000.0,
    SCOUT:   100.0,
    WORKER:  300.0,
    MINER:   500.0,
}
MAX_CRYSTAL_ENERGY = 50.0
MAX_MINE_ENERGY    = 1000.0


def _log_norm(energy: float, scale: float) -> float:
    """
    Log normalization: log(1 + energy) / log(1 + scale)

    Γιατί log αντί για linear normalization για factory;
    Η factory μπορεί να έχει 500 ή 5000 ενέργεια.
    Με linear min(e/2000, 1): τιμές > 2000 κόβονται στο 1 → χάνεται πληροφορία.
    Με log: 500→~0.5, 1000→~0.65, 2000→~0.8, 5000→~0.97 — ομαλή συμπίεση.
    """
    return math.log1p(energy) / math.log1p(scale)


# ── Βοηθητικές ────────────────────────────────────────────────────────────────

def _cell_to_grid(col, row, south_bound):
    """
    Μετατρέπει (col, row) του παιχνιδιού σε (grid_row, grid_col) για τον πίνακα.
    Το grid_row=0 αντιστοιχεί στη νοτιότερη σειρά (south_bound),
    το grid_row=19 στη βορειότερη (south_bound + 19).
    Επιστρέφει None αν το κελί είναι εκτός ορατού παραθύρου.
    """
    grid_row = row - south_bound
    grid_col = col
    if 0 <= grid_row < GRID_H and 0 <= grid_col < GRID_W:
        return grid_row, grid_col
    return None


def _parse_cell(key):
    """'col,row' string → (col, row) tuple."""
    c, r = key.split(",")
    return int(c), int(r)


# ── Κύρια συνάρτηση ────────────────────────────────────────────────────────────

def obs_to_tensor(obs, config, current_step: int = 0):
    """
    Μετατρέπει ένα obs object σε:
      - grid tensor:   (15, 20, 20) float32
      - scalar tensor: (4,)         float32  [step_norm, scroll_urgency,
                                               factory_jump_cd, factory_build_cd]

    Args:
        obs:          Το observation object
        config:       Το configuration object
        current_step: Ο τρέχων αριθμός step (0-based) για τα scalar features

    Returns:
        grid:    torch.Tensor (15, 20, 20)
        scalars: torch.Tensor (4,)
    """
    south = obs.southBound
    W = config.width   # 20
    H = config.height  # 20

    # Αρχικοποίηση: μηδενικός πίνακας (15, 20, 20)
    grid = np.zeros((N_CHANNELS, H, W), dtype=np.float32)

    # ── Channels 0-4: Walls + Fog ─────────────────────────────────────────────
    #
    # obs.walls: flat array μεγέθους H*W
    # index = (row - south) * W + col
    # Τιμή -1 = fog, αλλιώς bitfield: N=1, E=2, S=4, W=8
    #
    for idx, wall_val in enumerate(obs.walls):
        grid_row = idx // W   # σειρά μέσα στο 20x20 παράθυρο
        grid_col = idx % W

        if wall_val == -1:
            # Fog of war
            grid[4, grid_row, grid_col] = 1.0
        else:
            # Αποκωδικοποίηση bitfield για κάθε κατεύθυνση
            grid[0, grid_row, grid_col] = float(bool(wall_val & 1))  # North
            grid[1, grid_row, grid_col] = float(bool(wall_val & 2))  # East
            grid[2, grid_row, grid_col] = float(bool(wall_val & 4))  # South
            grid[3, grid_row, grid_col] = float(bool(wall_val & 8))  # West

    # ── Channels 5-9: Robots ──────────────────────────────────────────────────
    #
    # data format: [type, col, row, energy, owner, move_cd, jump_cd, build_cd]
    # Channel ανά τύπο (δικά μας): 5=Factory, 6=Scout, 7=Worker, 8=Miner
    # Channel 9 για εχθρικά (όλοι τύποι μαζί)
    #
    own_channel = {FACTORY: 5, SCOUT: 6, WORKER: 7, MINER: 8}

    for uid, data in obs.robots.items():
        rtype, col, row, energy, owner = data[0], data[1], data[2], data[3], data[4]

        pos = _cell_to_grid(col, row, south)
        if pos is None:
            continue

        grid_row, grid_col = pos
        # Log normalization — καλύτερη από linear για factory (χωρίς cap)
        scale = LOG_ENERGY_SCALE.get(rtype, 1000.0)
        normalized_energy = min(_log_norm(energy, scale), 1.0)

        if owner == obs.player:
            # Δικό μας robot — channel ανάλογα με τον τύπο
            ch = own_channel[rtype]
            grid[ch, grid_row, grid_col] = normalized_energy
        else:
            # Εχθρικό robot — channel 9 (δεν διακρίνουμε τύπο εχθρικών)
            grid[9, grid_row, grid_col] = 1.0

    # ── Channel 10: Crystals ──────────────────────────────────────────────────
    #
    # Ορατοί κρύσταλλοι — ξεχνιούνται αν βγουν από οπτικό πεδίο
    #
    for key, energy in obs.crystals.items():
        col, row = _parse_cell(key)
        pos = _cell_to_grid(col, row, south)
        if pos is not None:
            grid[10, pos[0], pos[1]] = min(energy / MAX_CRYSTAL_ENERGY, 1.0)

    # ── Channels 11-12: Mines (δικά και εχθρικά) ─────────────────────────────
    #
    # Τα mines θυμόμαστε μόνιμα αφού τα δούμε
    # data format: [energy, maxEnergy, owner]
    #
    for key, mine_data in obs.mines.items():
        col, row = _parse_cell(key)
        pos = _cell_to_grid(col, row, south)
        if pos is None:
            continue

        mine_energy, mine_max, mine_owner = mine_data[0], mine_data[1], mine_data[2]
        normalized = min(mine_energy / MAX_MINE_ENERGY, 1.0)

        if mine_owner == obs.player:
            grid[11, pos[0], pos[1]] = normalized  # δικό mine
        else:
            grid[12, pos[0], pos[1]] = normalized  # εχθρικό mine

    # ── Channel 13: Mining Nodes ──────────────────────────────────────────────
    for key in obs.miningNodes:
        col, row = _parse_cell(key)
        pos = _cell_to_grid(col, row, south)
        if pos is not None:
            grid[13, pos[0], pos[1]] = 1.0

    # ── Channel 14: Danger Gradient ── ΝΕΟ v2 ────────────────────────────────
    #
    # Κάθε σειρά παίρνει τιμή ανάλογη της απόστασής της από το south boundary.
    #   grid_row=0  (= southBound)     → 0.0  (άμεσος κίνδυνος)
    #   grid_row=19 (= southBound+19)  → 1.0  (ασφαλής)
    #
    # Γιατί χρειαζόμαστε αυτό;
    # Ο agent ήδη βλέπει πού είναι το factory μέσω του channel 5.
    # Αλλά το CNN δεν ξέρει ΠΟΙΑ σειρά είναι "κοντά στον θάνατο".
    # Αυτό το channel δίνει ένα σταθερό spatial σήμα κινδύνου.
    #
    for grid_row in range(H):
        grid[14, grid_row, :] = grid_row / (H - 1)   # 0.0 → 1.0

    # ── Scalar features ── ΝΕΟ v2 ────────────────────────────────────────────
    #
    # Αυτές οι τιμές δεν ταιριάζουν σε spatial channel (είναι global),
    # οπότε τις επιστρέφουμε ξεχωριστά. Θα concatenate-αρθούν αργότερα
    # στο policy, μετά το CNN και πριν το Memory.
    #
    max_steps = getattr(config, "episodeSteps", 501)

    # step_norm: πού βρισκόμαστε χρονικά στο παιχνίδι (0=αρχή, 1=τέλος)
    step_norm = min(current_step / max_steps, 1.0)

    # scroll_urgency: πόσο γρήγορο είναι το scroll τώρα
    # Το παιχνίδι ξεκινά με scroll κάθε scrollStartInterval turns
    # και φτάνει σε 1 turn/scroll στο scrollRampSteps.
    # Υπολογίζουμε το τρέχον interval και το κανονικοποιούμε.
    start_interval = getattr(config, "scrollStartInterval", 4)
    end_interval   = getattr(config, "scrollEndInterval",   1)
    ramp_steps     = getattr(config, "scrollRampSteps",     400)

    if current_step >= ramp_steps:
        current_interval = end_interval
    else:
        # Γραμμική interpolation: start_interval → end_interval
        t = current_step / ramp_steps
        current_interval = start_interval + t * (end_interval - start_interval)

    # urgency: 0=αργό scroll, 1=max ταχύτητα
    scroll_urgency = 1.0 - (current_interval - end_interval) / (start_interval - end_interval + 1e-8)
    scroll_urgency = float(np.clip(scroll_urgency, 0.0, 1.0))

    # Factory cooldowns ── ΝΕΟ v3 ─────────────────────────────────────────────
    #
    # Χωρίς αυτά ο agent στέλνει JUMP_NORTH ενώ είναι σε cooldown.
    # Το παιχνίδι αγνοεί σιωπηλά την εντολή → ο agent δεν καταλαβαίνει γιατί
    # δεν κινείται, και μαθαίνει λάθος πολιτική.
    #
    # data format: [type, col, row, energy, owner, move_cd, jump_cd, build_cd]
    # Κανονικοποίηση: cooldown_remaining / max_cooldown → [0, 1]
    #   0.0 = έτοιμο να χρησιμοποιηθεί
    #   1.0 = μόλις χρησιμοποιήθηκε, μέγιστη αναμονή
    #
    max_jump_cd  = max(getattr(config, "jumpCooldown",  20), 1)
    max_build_cd = max(getattr(config, "buildCooldown", 15), 1)

    factory_jump_cd_norm  = 0.0
    factory_build_cd_norm = 0.0
    for uid, data in obs.robots.items():
        if data[0] == FACTORY and data[4] == obs.player:
            jump_cd  = data[6] if len(data) > 6 else 0
            build_cd = data[7] if len(data) > 7 else 0
            factory_jump_cd_norm  = float(np.clip(jump_cd  / max_jump_cd,  0.0, 1.0))
            factory_build_cd_norm = float(np.clip(build_cd / max_build_cd, 0.0, 1.0))
            break

    scalars = torch.tensor(
        [step_norm, scroll_urgency, factory_jump_cd_norm, factory_build_cd_norm],
        dtype=torch.float32,
    )

    return torch.from_numpy(grid), scalars


# ── Ονόματα channels (για visualization και debugging) ─────────────────────────

CHANNEL_NAMES = [
    "Wall North",
    "Wall East",
    "Wall South",
    "Wall West",
    "Fog of War",
    "Own Factory (energy)",
    "Own Scouts (energy)",
    "Own Workers (energy)",
    "Own Miners (energy)",
    "Enemy Robots",
    "Crystals (energy)",
    "Own Mines (energy)",
    "Enemy Mines (energy)",
    "Mining Nodes",
    "Danger Gradient",          # ΝΕΟ v2
]

SCALAR_NAMES = [
    "step_norm",
    "scroll_urgency",
    "factory_jump_cd",   # ΝΕΟ v3
    "factory_build_cd",  # ΝΕΟ v3
]

assert len(CHANNEL_NAMES) == N_CHANNELS, "Λάθος αριθμός channel names"
assert len(SCALAR_NAMES)  == N_SCALARS,  "Λάθος αριθμός scalar names"
