"""
tournament_advanced.py
======================
Σοφιστικέ rule-based agents με Scout/Miner στρατηγικές.
Round-robin tournament για να βρούμε τον καλύτερο "δάσκαλο".
"""
import sys
from pathlib import Path
from collections import deque, defaultdict
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from kaggle_environments import make

FACTORY, SCOUT, WORKER, MINER = 0, 1, 2, 3
DIRS = ("NORTH", "EAST", "WEST", "SOUTH")
OFFSETS = {"NORTH": (0,1), "EAST": (1,0), "WEST": (-1,0), "SOUTH": (0,-1)}
WALL_BITS = {"NORTH": 1, "EAST": 2, "SOUTH": 4, "WEST": 8}


# ── Κοινά BFS helpers (closure factory) ────────────────────────────────────────

def make_helpers(obs, config):
    width, south, north = config.width, obs.southBound, obs.northBound
    my = {uid: d for uid, d in obs.robots.items() if d[4] == obs.player}
    occ = {(d[1], d[2]): uid for uid, d in my.items()}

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
    return walls, can_move, can_jump, bfs, my, occ, width, south, north


def factory_bfs_move(uid, data, obs, config, reserved, helpers):
    """Κοινή λογική Factory: BFS βόρεια + panic jump. Επιστρέφει action ή None."""
    walls, can_move, can_jump, bfs, my, occ, width, south, north = helpers
    col, row = data[1], data[2]
    move_cd = data[5] if len(data) > 5 else 0
    jump_cd = data[6] if len(data) > 6 else 0
    gap = row - south

    if gap <= 2 and south > 0 and jump_cd == 0 and can_jump(col, row, "NORTH"):
        nxt = (col, row+2)
        if nxt not in reserved and nxt not in occ:
            return "JUMP_NORTH", nxt

    step = bfs((col, row), [(tc, min(north, row+20)) for tc in range(width)])
    if not step and jump_cd <= 1:
        # jump-aware fallback
        for d in ("NORTH","EAST","WEST"):
            if jump_cd == 0 and can_jump(col, row, d):
                dc, dr = OFFSETS[d]
                return f"JUMP_{d}", (col+2*dc, row+2*dr)
    if move_cd <= 1 and step:
        if step.startswith("JUMP_"):
            d = step.split("_")[1]; nxt = (col+2*OFFSETS[d][0], row+2*OFFSETS[d][1])
        else:
            nxt = (col+OFFSETS[step][0], row+OFFSETS[step][1])
        if nxt not in reserved and nxt not in occ:
            return step, nxt
    return "IDLE", None


# ── Agent A1: Pure BFS ──────────────────────────────────────────────────────────

def make_a1():
    def agent(obs, config):
        helpers = make_helpers(obs, config)
        my = helpers[4]; reserved = set(); actions = {}
        for uid, data in my.items():
            if data[0] == FACTORY:
                act, res = factory_bfs_move(uid, data, obs, config, reserved, helpers)
                actions[uid] = act
                if res: reserved.add(res)
            else:
                actions[uid] = "NORTH"
        return actions
    return agent


# ── Agent A2: BFS + Scout (εξερεύνηση + crystals) ─────────────────────────────

def make_a2():
    def agent(obs, config):
        helpers = make_helpers(obs, config)
        walls, can_move, can_jump, bfs, my, occ, width, south, north = helpers
        reserved = set(); actions = {}
        crystals = {tuple(map(int,k.split(","))): v for k,v in obs.crystals.items()}
        scouts = sum(1 for d in my.values() if d[0] == SCOUT)

        # Factory πρώτα
        for uid, data in my.items():
            if data[0] != FACTORY: continue
            col, row, energy = data[1], data[2], data[3]
            build_cd = data[7] if len(data) > 7 else 0
            # Χτίσε 1 Scout νωρίς (φθηνό, βοηθά εξερεύνηση)
            if scouts == 0 and build_cd == 0 and energy >= config.scoutCost + 100:
                actions[uid] = "BUILD_SCOUT"; scouts += 1
            else:
                act, res = factory_bfs_move(uid, data, obs, config, reserved, helpers)
                actions[uid] = act
                if res: reserved.add(res)

        # Scout: μάζεψε crystal αν κοντά, αλλιώς βόρεια (μειώνει fog)
        for uid, data in my.items():
            if data[0] != SCOUT: continue
            col, row, energy = data[1], data[2], data[3]
            move_cd = data[5] if len(data) > 5 else 0
            if move_cd > 1: actions[uid] = "IDLE"; continue
            near = sorted([(abs(c[0]-col)+abs(c[1]-row), c) for c in crystals
                           if abs(c[0]-col)+abs(c[1]-row) <= 6])
            done = False
            if near and energy < 90:
                step = bfs((col, row), [near[0][1]], depth=7)
                if step:
                    nxt = (col+OFFSETS[step][0], row+OFFSETS[step][1])
                    if nxt not in reserved and nxt not in occ:
                        actions[uid] = step; reserved.add(nxt); done = True
            if not done:
                if can_move(col, row, "NORTH"):
                    nxt = (col, row+1)
                    if nxt not in reserved and nxt not in occ:
                        actions[uid] = "NORTH"; reserved.add(nxt); done = True
            if not done: actions[uid] = "IDLE"

        for uid, data in my.items():
            if uid not in actions: actions[uid] = "NORTH"
        return actions
    return agent


# ── Agent A3: BFS + Miner (οικονομία) ─────────────────────────────────────────

def make_a3():
    def agent(obs, config):
        helpers = make_helpers(obs, config)
        walls, can_move, can_jump, bfs, my, occ, width, south, north = helpers
        reserved = set(); actions = {}
        nodes = {tuple(map(int,k.split(","))) for k in obs.miningNodes}
        miners = sum(1 for d in my.values() if d[0] == MINER)

        for uid, data in my.items():
            if data[0] != FACTORY: continue
            col, row, energy = data[1], data[2], data[3]
            build_cd = data[7] if len(data) > 7 else 0
            # Χτίσε Miner αν βλέπουμε mining node κοντά & έχουμε ενέργεια
            node_near = any(abs(n[0]-col)+abs(n[1]-row) <= 4 for n in nodes)
            if (miners == 0 and node_near and build_cd == 0
                    and energy >= config.minerCost + 150):
                actions[uid] = "BUILD_MINER"; miners += 1
            else:
                act, res = factory_bfs_move(uid, data, obs, config, reserved, helpers)
                actions[uid] = act
                if res: reserved.add(res)

        # Miner: πήγαινε σε mining node και TRANSFORM
        for uid, data in my.items():
            if data[0] != MINER: continue
            col, row = data[1], data[2]
            move_cd = data[5] if len(data) > 5 else 0
            if (col, row) in nodes:
                actions[uid] = "TRANSFORM"; continue
            if move_cd > 1: actions[uid] = "IDLE"; continue
            if nodes:
                tgt = min(nodes, key=lambda n: abs(n[0]-col)+abs(n[1]-row))
                step = bfs((col, row), [tgt], depth=8)
                if step:
                    nxt = (col+OFFSETS[step][0], row+OFFSETS[step][1])
                    if nxt not in reserved and nxt not in occ:
                        actions[uid] = step; reserved.add(nxt); continue
            actions[uid] = "NORTH" if can_move(col, row, "NORTH") else "IDLE"

        for uid, data in my.items():
            if uid not in actions: actions[uid] = "NORTH"
        return actions
    return agent


# ── Agent A4: BFS + Scout + Miner (πλήρης) ────────────────────────────────────

def make_a4():
    a2 = make_a2(); a3 = make_a3()
    def agent(obs, config):
        # Συνδυασμός: αν υπάρχει mining node κοντά → A3 logic, αλλιώς A2
        nodes = {tuple(map(int,k.split(","))) for k in obs.miningNodes}
        my = {uid: d for uid, d in obs.robots.items() if d[4] == obs.player}
        fac = next((d for d in my.values() if d[0] == FACTORY), None)
        if fac and nodes:
            col, row = fac[1], fac[2]
            if any(abs(n[0]-col)+abs(n[1]-row) <= 4 for n in nodes):
                return a3(obs, config)
        return a2(obs, config)
    return agent


# ── Tournament ─────────────────────────────────────────────────────────────────

def run_tournament(agents, n_games=20):
    names = list(agents.keys())
    N = len(names)
    win_matrix = np.zeros((N, N))
    standings = defaultdict(lambda: {"w":0,"l":0,"d":0})

    print(f"Tournament: {N} agents × {n_games} games/matchup\n")
    print(f"{'Matchup':<40} {'W':>4} {'L':>4} {'D':>4}")
    print("─"*56)
    for i in range(N):
        for j in range(N):
            if i >= j: continue
            wa = wb = dr = 0
            for seed in range(n_games):
                env = make("crawl", configuration={"randomSeed": seed*13+7})
                env.run([agents[names[i]](), agents[names[j]]()])
                r0, r1 = env.state[0].reward, env.state[1].reward
                if r0 > r1: wa += 1
                elif r1 > r0: wb += 1
                else: dr += 1
            win_matrix[i][j] = wa/n_games*100
            win_matrix[j][i] = wb/n_games*100
            standings[names[i]]["w"] += wa; standings[names[i]]["l"] += wb; standings[names[i]]["d"] += dr
            standings[names[j]]["w"] += wb; standings[names[j]]["l"] += wa; standings[names[j]]["d"] += dr
            print(f"{names[i]:<22} vs {names[j]:<14} {wa:>4} {wb:>4} {dr:>4}")

    print("\n" + "═"*56)
    print(f"{'Agent':<24} {'W':>5} {'L':>5} {'D':>5} {'Win%':>7}")
    print("─"*56)
    for name in sorted(names, key=lambda n: standings[n]["w"], reverse=True):
        s = standings[name]; tot = s["w"]+s["l"]+s["d"]
        print(f"{name:<24} {s['w']:>5} {s['l']:>5} {s['d']:>5} {s['w']/tot*100:>6.1f}%")
    return standings


if __name__ == "__main__":
    agents = {
        "A1 (Pure BFS)":       make_a1,
        "A2 (BFS+Scout)":      make_a2,
        "A3 (BFS+Miner)":      make_a3,
        "A4 (BFS+Scout+Miner)":make_a4,
    }
    run_tournament(agents, n_games=50)