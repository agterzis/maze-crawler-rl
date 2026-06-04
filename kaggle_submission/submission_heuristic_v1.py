"""
Heuristic v1 — Pure Racer
Πάντα NORTH/JUMP_NORTH. Απλή αλλά αποτελεσματική στρατηγική.
"""
from collections import deque

FACTORY, SCOUT, WORKER, MINER = 0, 1, 2, 3
WALL_N, WALL_E, WALL_S, WALL_W = 1, 2, 4, 8


def has_road(obs, config, col, row, direction):
    south = obs.southBound
    offsets = {"NORTH": (0,1), "EAST": (1,0), "WEST": (-1,0), "SOUTH": (0,-1)}
    bits = {"NORTH": WALL_N, "EAST": WALL_E, "SOUTH": WALL_S, "WEST": WALL_W}
    dc, dr = offsets[direction]
    nc, nr = col + dc, row + dr
    if not (0 <= nc < config.width and south <= nr <= obs.northBound):
        return False
    idx = (row - south) * config.width + col
    if idx < 0 or idx >= len(obs.walls):
        return False
    val = obs.walls[idx]
    if val == -1:
        return True  # fog — assume passable
    return not bool(val & bits[direction])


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