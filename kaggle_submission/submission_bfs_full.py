"""
BFS Full Agent — "δάσκαλος" για Imitation Learning
====================================================
Χρησιμοποιεί:
  - Factory: BFS pathfinding, JUMP_NORTH, BUILD_SCOUT, BUILD_WORKER
  - Scout:   εξερεύνηση + συλλογή crystals + μεταφορά ενέργειας στο Factory
  - Worker:  REMOVE_NORTH για να ανοίγει διαδρόμους
"""
from collections import deque

FACTORY, SCOUT, WORKER, MINER = 0, 1, 2, 3
DIRS = ("NORTH", "EAST", "WEST", "SOUTH")
OFFSETS = {"NORTH": (0, 1), "EAST": (1, 0), "WEST": (-1, 0), "SOUTH": (0, -1)}
WALL_BITS = {"NORTH": 1, "EAST": 2, "SOUTH": 4, "WEST": 8}


def agent(obs, config):
    actions = {}
    width   = config.width
    south   = obs.southBound
    north   = obs.northBound

    my     = {uid: d for uid, d in obs.robots.items() if d[4] == obs.player}
    occ    = {(d[1], d[2]): uid for uid, d in my.items()}
    reserv = set()

    # ── helpers ────────────────────────────────────────────────────────────────

    def walls(c, r):
        idx = (r - south) * width + c
        if 0 <= c < width and 0 <= idx < len(obs.walls) and obs.walls[idx] != -1:
            return obs.walls[idx]
        return 0

    def can_move(c, r, d):
        dc, dr = OFFSETS[d]
        nc, nr = c + dc, r + dr
        if not (0 <= nc < width and south <= nr <= north): return False
        if walls(c, r) & WALL_BITS[d]: return False
        return True

    def can_jump(c, r, d):
        dc, dr = OFFSETS[d]
        nc, nr = c + 2*dc, r + 2*dr
        if not (0 <= nc < width and south <= nr <= north): return False
        if walls(nc, nr) == 15: return False
        return True

    def do(uid, act, res=None):
        actions[uid] = act
        if res: reserv.add(res)

    def bfs(start, goals, depth=20):
        if not goals: return None
        q, seen, g = deque([(start, None, 0)]), {start}, set(goals)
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

    def bfs_jump(start, goals, jcd, depth=20):
        if not goals: return None
        q, best, g = deque([(0, start, None, jcd)]), {start: jcd}, set(goals)
        while q:
            dist, pos, first, jr = q.popleft()
            if pos in g and dist > 0: return first
            if dist >= depth: continue
            for d in DIRS:
                if can_move(pos[0], pos[1], d):
                    nxt = (pos[0]+OFFSETS[d][0], pos[1]+OFFSETS[d][1])
                    if nxt != start and nxt in occ: continue
                    nj = max(0, jr-1)
                    if nxt not in best or nj < best[nxt]:
                        best[nxt] = nj; q.append((dist+1, nxt, first or d, nj))
            if jr == 0:
                for d in DIRS:
                    if can_jump(pos[0], pos[1], d):
                        nxt = (pos[0]+2*OFFSETS[d][0], pos[1]+2*OFFSETS[d][1])
                        if nxt != start and nxt in occ: continue
                        nj = 20
                        if nxt not in best or nj < best[nxt]:
                            best[nxt] = nj
                            q.append((dist+1, nxt, first or f"JUMP_{d}", nj))
        return None

    # ── counts ─────────────────────────────────────────────────────────────────
    counts   = {rt: sum(1 for d in my.values() if d[0]==rt) for rt in range(4)}
    crystals = {tuple(map(int,k.split(","))): v for k,v in obs.crystals.items()}

    # ── sort: Factory πρώτα, μετά Scout, μετά Worker ───────────────────────────
    ordered = sorted(my.items(), key=lambda x: (
        0 if x[1][0]==FACTORY else 1 if x[1][0]==SCOUT else 2, x[0]))

    for uid, data in ordered:
        rt       = data[0]
        col, row = data[1], data[2]
        energy   = data[3]
        move_cd  = data[5] if len(data)>5 else 0
        jump_cd  = data[6] if len(data)>6 else 0
        build_cd = data[7] if len(data)>7 else 0
        gap      = row - south

        # ── FACTORY ────────────────────────────────────────────────────────────
        if rt == FACTORY:

            # 1. Panic jump αν είμαστε κοντά στο south
            if gap <= 2 and south > 0 and jump_cd == 0 and can_jump(col, row, "NORTH"):
                nxt = (col, row+2)
                if nxt not in reserv and nxt not in occ:
                    do(uid, "JUMP_NORTH", nxt); continue

            # 2. Δώσε ενέργεια σε Scout/Worker αν είναι δίπλα και έχει λίγη
            for d in DIRS:
                nc, nr = col+OFFSETS[d][0], row+OFFSETS[d][1]
                nbr = occ.get((nc, nr))
                if nbr and nbr != uid:
                    nbr_data = my[nbr]
                    if nbr_data[0] in (SCOUT, WORKER) and nbr_data[3] <= 80:
                        do(uid, f"TRANSFER_{d}"); break
            if uid in actions: continue

            # 3. Χτίσε Scout αν δεν έχουμε κανέναν και έχουμε αρκετή ενέργεια
            if (counts[SCOUT] == 0 and build_cd == 0
                    and energy >= config.scoutCost + 100):
                spawn = (col, row+1)
                if (row+1 <= north and not (walls(col, row) & 1)
                        and spawn not in occ and spawn not in reserv):
                    do(uid, "BUILD_SCOUT", spawn)
                    counts[SCOUT] += 1; continue

            # 4. BFS pathfinding βόρεια
            step = bfs((col,row),
                       [(tc, min(north, row+20)) for tc in range(width)])
            if not step and jump_cd <= 1:
                step = bfs_jump((col,row),
                                [(tc, min(north, row+20)) for tc in range(width)],
                                jump_cd)

            # 5. Αν τελείως κολλημένος → χτίσε Worker ΜΟΝΟ αν έχουμε αρκετή ενέργεια
            if not step and build_cd <= 1 and counts[WORKER] < 1:
                spawn = (col, row+1)
                if (row+1 <= north and spawn not in occ
                        and spawn not in reserv
                        and energy >= config.workerCost + 200):  # +200 buffer
                    do(uid, "BUILD_WORKER", spawn)
                    counts[WORKER] += 1; continue

            if move_cd <= 1 and step:
                if step.startswith("JUMP_"):
                    d = step.split("_")[1]
                    nxt = (col+2*OFFSETS[d][0], row+2*OFFSETS[d][1])
                else:
                    nxt = (col+OFFSETS[step][0], row+OFFSETS[step][1])
                if nxt not in reserv and nxt not in occ:
                    do(uid, step, nxt); continue
            do(uid, "IDLE")

        # ── SCOUT ──────────────────────────────────────────────────────────────
        elif rt == SCOUT:
            # Scout στρατηγική:
            # α) Αν πολύ κοντά στο south → τρέξε βόρεια
            # β) Αν βλέπει crystal κοντά → πήγαινε να το μαζέψεις
            # γ) Αλλιώς → εξερεύνησε (πήγαινε βόρεια + πλευρικά)

            if move_cd <= 1:
                # α) Επικίνδυνη ζώνη
                if gap <= 3:
                    if can_move(col, row, "NORTH"):
                        nxt = (col, row+1)
                        if nxt not in reserv and nxt not in occ:
                            do(uid, "NORTH", nxt); continue

                # β) Κοντινός κρύσταλλος (εντός 6 κελιών)
                near = [(abs(c[0]-col)+abs(c[1]-row), c)
                        for c in crystals if abs(c[0]-col)+abs(c[1]-row) <= 6]
                if near:
                    near.sort()
                    target = [near[0][1]]
                    step = bfs((col, row), target, depth=8)
                    if step:
                        nxt = (col+OFFSETS[step][0], row+OFFSETS[step][1])
                        if nxt not in reserv and nxt not in occ:
                            do(uid, step, nxt); continue

                # γ) Εξερεύνηση — πήγαινε βόρεια με πλευρική κίνηση
                # Ψάχνουμε cells βόρεια που δεν έχουμε δει (fog)
                fog_targets = []
                for dr in range(1, 8):
                    for dc in range(-3, 4):
                        tc, tr = col+dc, row+dr
                        if 0 <= tc < width and south <= tr <= north:
                            fog_targets.append((tc, tr))

                step = bfs((col, row), fog_targets, depth=10)
                if step:
                    nxt = (col+OFFSETS[step][0], row+OFFSETS[step][1])
                    if nxt not in reserv and nxt not in occ:
                        do(uid, step, nxt); continue

                # Fallback: απλά βόρεια
                if can_move(col, row, "NORTH"):
                    nxt = (col, row+1)
                    if nxt not in reserv and nxt not in occ:
                        do(uid, "NORTH", nxt); continue
            do(uid, "IDLE")

        # ── WORKER ─────────────────────────────────────────────────────────────
        elif rt == WORKER:
            f_uid = next((u for u,d in my.items() if d[0]==FACTORY), None)
            if f_uid and move_cd <= 1:
                fx, fy = my[f_uid][1], my[f_uid][2]

                # Αν υπάρχει τοίχος βόρεια και έχουμε ενέργεια → γκρέμισέ τον
                if (walls(col, row) & 1) and energy >= 100:
                    do(uid, "REMOVE_NORTH"); continue

                # Πήγαινε μπροστά από το Factory για να ανοίξεις δρόμο
                targets = [(fx, min(north, fy+3))]
                step = bfs((col, row), targets, depth=10)
                if step:
                    nxt = (col+OFFSETS[step][0], row+OFFSETS[step][1])
                    if nxt not in reserv and nxt not in occ:
                        do(uid, step, nxt); continue

                if can_move(col, row, "NORTH"):
                    nxt = (col, row+1)
                    if nxt not in reserv and nxt not in occ:
                        do(uid, "NORTH", nxt); continue
            do(uid, "IDLE")

        if uid not in actions:
            do(uid, "IDLE")

    return actions
