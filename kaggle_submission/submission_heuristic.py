"""
Maze Crawler — Heuristic Agent
================================
Rule-based agent: Factory πάντα κινείται βόρεια.
Προτεραιότητα: JUMP_NORTH > NORTH > EAST/WEST (αν υπάρχει τοίχος).
"""

FACTORY, SCOUT, WORKER, MINER = 0, 1, 2, 3
WALL_N, WALL_E, WALL_S, WALL_W = 1, 2, 4, 8


def has_wall(obs, config, col, row, direction):
    south = obs.southBound
    idx = (row - south) * config.width + col
    if idx < 0 or idx >= len(obs.walls):
        return True
    val = obs.walls[idx]
    if val == -1:
        return False  # fog — assume passable
    bits = {"NORTH": WALL_N, "EAST": WALL_E, "SOUTH": WALL_S, "WEST": WALL_W}
    return bool(val & bits[direction])


def agent(obs, config):
    actions = {}

    for uid, data in obs.robots.items():
        if data[4] != obs.player:
            continue

        rtype = data[0]
        col, row = data[1], data[2]
        jump_cd  = data[6] if len(data) > 6 else 0

        if rtype == FACTORY:
            # 1. Jump north αν είναι διαθέσιμο
            if jump_cd == 0:
                actions[uid] = "JUMP_NORTH"
            # 2. Κινήσου βόρεια αν δεν υπάρχει τοίχος
            elif not has_wall(obs, config, col, row, "NORTH"):
                actions[uid] = "NORTH"
            # 3. Πήγαινε πλευρικά για να ξεφύγεις από τοίχο
            elif not has_wall(obs, config, col, row, "EAST"):
                actions[uid] = "EAST"
            elif not has_wall(obs, config, col, row, "WEST"):
                actions[uid] = "WEST"
            else:
                actions[uid] = "IDLE"
        else:
            # Όλα τα άλλα robots: απλά βόρεια
            actions[uid] = "NORTH"

    return actions