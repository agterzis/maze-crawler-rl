"""
Heuristic v2 — Scout Builder + Racer
Χτίζει Scout για crystals/εξερεύνηση, μετά τρέχει βόρεια.
"""
from collections import deque

FACTORY, SCOUT, WORKER, MINER = 0, 1, 2, 3
WALL_N, WALL_E, WALL_S, WALL_W = 1, 2, 4, 8
DIRS = ("NORTH", "EAST", "WEST", "SOUTH")
OFFSETS = {"NORTH": (0,1), "EAST": (1,0), "WEST": (-1,0), "SOUTH": (0,-1)}
WALL_BITS = {"NORTH": WALL_N, "EAST": WALL_E, "SOUTH": WALL_S, "WEST": WALL_W}

_tabu = {}


def has_road(obs, config, col, row, direction):
    south = obs.southBound
    dc, dr = OFFSETS[direction]
    nc, nr = col + dc, row + dr
    if not (0 <= nc < config.width and south <= nr <= obs.northBound):
        return False
    idx = (row - south) * config.width + col
    if idx < 0 or idx >= len(obs.walls): return False
    val = obs.walls[idx]
    if val == -1: return True
    return not bool(val & WALL_BITS[direction])


def nearest_crystal(obs, col, row):
    best, best_dist = None, 999
    for key in obs.crystals:
        cx, cy = map(int, key.split(","))
        d = abs(cx - col) + abs(cy - row)
        if d < best_dist:
            best_dist = d
            best = (cx, cy)
    return best


def neighbor_dir(col, row, tx, ty):
    if ty > row: return "NORTH"
    if ty < row: return "SOUTH"
    if tx > col: return "EAST"
    if tx < col: return "WEST"
    return None


def agent(obs, config):
    actions = {}
    my_robots = {uid: d for uid, d in obs.robots.items() if d[4] == obs.player}
    scout_count = sum(1 for d in my_robots.values() if d[0] == SCOUT)

    for uid, data in my_robots.items():
        rtype, col, row, energy = data[0], data[1], data[2], data[3]
        jump_cd  = data[6] if len(data) > 6 else 0
        build_cd = data[7] if len(data) > 7 else 0

        if rtype == FACTORY:
            # Χτίσε Scout αν δεν έχουμε και έχουμε αρκετή ενέργεια
            if scout_count == 0 and build_cd == 0 and energy >= config.scoutCost + 50:
                actions[uid] = "BUILD_SCOUT"
                scout_count += 1
            elif has_road(obs, config, col, row, "NORTH"):
                actions[uid] = "NORTH"
            elif jump_cd == 0:
                actions[uid] = "JUMP_NORTH"
            elif has_road(obs, config, col, row, "EAST"):
                actions[uid] = "EAST"
            elif has_road(obs, config, col, row, "WEST"):
                actions[uid] = "WEST"
            else:
                actions[uid] = "IDLE"

        elif rtype == SCOUT:
            # Scout: μάζεψε crystals, αλλιώς πήγαινε βόρεια
            crystal = nearest_crystal(obs, col, row)
            if crystal and energy < 80:
                nb = neighbor_dir(col, row, crystal[0], crystal[1])
                actions[uid] = nb if nb else "NORTH"
            else:
                actions[uid] = "NORTH"

        else:
            actions[uid] = "NORTH"

    return actions