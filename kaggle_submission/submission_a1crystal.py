"""
A1-crystal — Pure BFS + opportunistic crystal grab
====================================================
Ο καλύτερος rule-based agent μας (tournament winner).
BFS pathfinding βόρεια + μάζεμα crystal ΜΟΝΟ όταν είναι στη διαδρομή
(χωρίς detour) → extra ενέργεια → νίκη στα tiebreakers.
"""
from collections import deque

FACTORY, SCOUT, WORKER, MINER = 0, 1, 2, 3
DIRS = ("NORTH", "EAST", "WEST", "SOUTH")
OFFSETS = {"NORTH": (0,1), "EAST": (1,0), "WEST": (-1,0), "SOUTH": (0,-1)}
WALL_BITS = {"NORTH": 1, "EAST": 2, "SOUTH": 4, "WEST": 8}


def agent(obs, config):
    width, south, north = config.width, obs.southBound, obs.northBound
    my = {uid: d for uid, d in obs.robots.items() if d[4] == obs.player}
    occ = {(d[1], d[2]): uid for uid, d in my.items()}
    crystals = {tuple(map(int, k.split(","))): v for k, v in obs.crystals.items()}
    reserved = set()
    actions = {}

    def walls(c, r):
        idx = (r - south) * width + c
        if 0 <= c < width and 0 <= idx < len(obs.walls) and obs.walls[idx] != -1:
            return obs.walls[idx]
        return 0
    def can_move(c, r, d):
        dc, dr = OFFSETS[d]; nc, nr = c+dc, r+dr
        if not (0 <= nc < width and south <= nr <= north): return False
        return not (walls(c, r) & WALL_BITS[d])
    def can_jump(c, r, d):
        dc, dr = OFFSETS[d]; nc, nr = c+2*dc, r+2*dr
        if not (0 <= nc < width and south <= nr <= north): return False
        return walls(nc, nr) != 15
    def bfs(start, goals, depth=20):
        if not goals: return None
        q = deque([(start, None, 0)]); seen = {start}; g = set(goals)
        while q:
            pos, first, dist = q.popleft()
            if pos in g and dist > 0: return first
            if dist >= depth: continue
            for d in DIRS:
                if can_move(pos[0], pos[1], d):
                    nxt = (pos[0]+OFFSETS[d][0], pos[1]+OFFSETS[d][1])
                    if nxt != start and nxt in occ: continue
                    if nxt not in seen:
                        seen.add(nxt); q.append((nxt, first or d, dist+1))
        return None

    for uid, data in my.items():
        if data[0] != FACTORY:
            actions[uid] = "NORTH"
            continue

        col, row = data[1], data[2]
        move_cd = data[5] if len(data) > 5 else 0
        jump_cd = data[6] if len(data) > 6 else 0
        gap = row - south

        # 1. Panic jump αν κοντά στο south
        if gap <= 2 and south > 0 and jump_cd == 0 and can_jump(col, row, "NORTH"):
            nxt = (col, row+2)
            if nxt not in reserved and nxt not in occ:
                actions[uid] = "JUMP_NORTH"; reserved.add(nxt); continue

        # 2. Grab crystal αν είναι σε γειτονικό κελί βόρεια/πλάι (χωρίς detour νότο)
        grabbed = False
        if move_cd <= 1:
            for d in ("NORTH", "EAST", "WEST"):
                dc, dr = OFFSETS[d]; nc, nr = col+dc, row+dr
                if (nc, nr) in crystals and can_move(col, row, d):
                    if (nc, nr) not in reserved and (nc, nr) not in occ:
                        actions[uid] = d; reserved.add((nc, nr)); grabbed = True; break
        if grabbed: continue

        # 3. BFS βόρεια
        step = bfs((col, row), [(tc, min(north, row+20)) for tc in range(width)])
        if not step and jump_cd == 0:
            for d in ("NORTH","EAST","WEST"):
                if can_jump(col, row, d):
                    dc, dr = OFFSETS[d]
                    actions[uid] = f"JUMP_{d}"; reserved.add((col+2*dc, row+2*dr))
                    step = "DONE"; break
        if step == "DONE": continue

        if move_cd <= 1 and step:
            if step.startswith("JUMP_"):
                d = step.split("_")[1]; nxt = (col+2*OFFSETS[d][0], row+2*OFFSETS[d][1])
            else:
                nxt = (col+OFFSETS[step][0], row+OFFSETS[step][1])
            if nxt not in reserved and nxt not in occ:
                actions[uid] = step; reserved.add(nxt); continue

        actions[uid] = "IDLE"

    return actions