"""
env/helpers.py
==============
Βοηθητικές συναρτήσεις για το Maze Crawler environment.

Βασίζονται στο getting-started notebook του Kaggle competition,
με επιπλέον documentation και μικρές επεκτάσεις.

Wall bitfield: N=1, E=2, S=4, W=8
Index στο flat array: (row - southBound) * width + col
"""

# ── Σταθερές κατεύθυνσης ──────────────────────────────────────────────────────

DIRS = {
    "NORTH": (0,  1),
    "SOUTH": (0, -1),
    "EAST":  (1,  0),
    "WEST":  (-1, 0),
}

WALL_BIT = {"NORTH": 1, "EAST": 2, "SOUTH": 4, "WEST": 8}

OPPOSITE = {"NORTH": "SOUTH", "SOUTH": "NORTH", "EAST": "WEST", "WEST": "EAST"}

# Τύποι robots (data[0])
ROBOT_TYPE = {0: "Factory", 1: "Scout", 2: "Worker", 3: "Miner"}
FACTORY, SCOUT, WORKER, MINER = 0, 1, 2, 3

ALL_DIRS = ["NORTH", "SOUTH", "EAST", "WEST"]


# ── Wall helpers ──────────────────────────────────────────────────────────────

def wall_at(obs, config, col, row):
    """
    Επιστρέφει το wall bitfield του κελιού (col, row).
    Επιστρέφει 0 αν το κελί είναι fog (αόρατο) ή εκτός ορίων.
    """
    idx = (row - obs.southBound) * config.width + col
    if 0 <= idx < len(obs.walls) and obs.walls[idx] != -1:
        return obs.walls[idx]
    return 0


def is_fog(obs, config, col, row):
    """True αν το κελί (col, row) είναι fog of war (δεν έχει εξερευνηθεί)."""
    idx = (row - obs.southBound) * config.width + col
    if 0 <= idx < len(obs.walls):
        return obs.walls[idx] == -1
    return True  # εκτός ορίων = θεωρείται fog


def has_road(obs, config, col, row, direction):
    """True αν δεν υπάρχει τοίχος προς `direction` από το κελί (col, row)."""
    return not (wall_at(obs, config, col, row) & WALL_BIT[direction])


def open_directions(obs, config, col, row):
    """Επιστρέφει list με τις κατευθύνσεις που είναι ανοιχτές από (col, row)."""
    return [d for d in ALL_DIRS if has_road(obs, config, col, row, d)]


# ── Γεωμετρία ─────────────────────────────────────────────────────────────────

def neighbor(col, row, direction):
    """Επιστρέφει (col, row) ενός βήματος προς `direction`."""
    dc, dr = DIRS[direction]
    return col + dc, row + dr


def manhattan(col1, row1, col2, row2):
    """Manhattan distance μεταξύ δύο κελιών."""
    return abs(col1 - col2) + abs(row1 - row2)


def parse_cell(key):
    """
    Μετατρέπει το string key "col,row" (που χρησιμοποιείται στα
    obs.crystals, obs.mines, obs.miningNodes) σε (col, row) tuple.
    """
    c, r = key.split(",")
    return int(c), int(r)


# ── Robot helpers ─────────────────────────────────────────────────────────────

def my_robots(obs):
    """Dict {uid: data} με μόνο τα robots που ανήκουν στον τρέχοντα παίκτη."""
    return {uid: data for uid, data in obs.robots.items()
            if data[4] == obs.player}


def enemy_robots(obs):
    """Dict {uid: data} με τα ορατά εχθρικά robots."""
    return {uid: data for uid, data in obs.robots.items()
            if data[4] != obs.player}


def my_factory(obs):
    """
    Επιστρέφει (uid, data) του δικού μας Factory.
    Επιστρέφει (None, None) αν δεν βρεθεί (δεν πρέπει να συμβεί κανονικά).
    """
    for uid, data in my_robots(obs).items():
        if data[0] == FACTORY:
            return uid, data
    return None, None


def robots_by_type(obs):
    """
    Επιστρέφει dict {τύπος: [(uid, data), ...]} για τα δικά μας robots.
    Εύκολη πρόσβαση: robots_by_type(obs)[SCOUT] → list of (uid, data)
    """
    result = {FACTORY: [], SCOUT: [], WORKER: [], MINER: []}
    for uid, data in my_robots(obs).items():
        result[data[0]].append((uid, data))
    return result


# ── Κρύσταλλοι & Mines ────────────────────────────────────────────────────────

def visible_crystals(obs):
    """
    Επιστρέφει list of (col, row, energy) για τους ορατούς κρυστάλλους,
    ταξινομημένα από υψηλότερη σε χαμηλότερη ενέργεια.
    """
    result = []
    for key, energy in obs.crystals.items():
        col, row = parse_cell(key)
        result.append((col, row, energy))
    return sorted(result, key=lambda x: -x[2])


def nearest_crystal(obs, col, row):
    """
    Επιστρέφει (col, row, energy) του πλησιέστερου ορατού crystal
    από τη θέση (col, row). None αν δεν υπάρχουν ορατά crystals.
    """
    crystals = visible_crystals(obs)
    if not crystals:
        return None
    return min(crystals, key=lambda c: manhattan(col, row, c[0], c[1]))


def known_mines(obs):
    """
    Επιστρέφει list of (col, row, energy, owner) για όλα τα γνωστά mines.
    Τα mines θυμόμαστε μόνιμα αφού τα δούμε.
    """
    result = []
    for key, data in obs.mines.items():
        col, row = parse_cell(key)
        result.append((col, row, data[0], data[2]))  # col, row, energy, owner
    return result


# ── Boundary helpers ──────────────────────────────────────────────────────────

def safety_margin(obs, col, row):
    """
    Πόσες σειρές πάνω από το south boundary βρίσκεται το κελί (col, row).
    Αρνητικό = ήδη κάτω από τη γραμμή θανάτου.
    """
    return row - obs.southBound


def scroll_speed(obs, config):
    """
    Εκτιμά την τρέχουσα ταχύτητα scroll (turns per advance).
    Βασίζεται στο step που μπορούμε να υπολογίσουμε από τη θέση του boundary.
    """
    # Γραμμική interpolation από scrollStartInterval → scrollEndInterval
    # στα πρώτα scrollRampSteps steps.
    # Δεν έχουμε άμεση πρόσβαση στο step, αλλά το southBound αυξάνεται.
    return config.scrollStartInterval  # conservative estimate
