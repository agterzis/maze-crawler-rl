"""
tournament_micro.py
===================
Micro-variants του A1 (Pure BFS) — ψάχνουμε ακόμα καλύτερο.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from training.tournament_advanced import (
    make_helpers, make_a1, run_tournament,
    FACTORY, DIRS, OFFSETS, WALL_BITS,
)


def factory_move(data, obs, config, reserved, helpers,
                 depth=20, proactive_jump=False, grab_crystals=False, crystals=None):
    """Παραμετροποιημένη Factory λογική."""
    walls, can_move, can_jump, bfs, my, occ, width, south, north = helpers
    col, row = data[1], data[2]
    move_cd = data[5] if len(data) > 5 else 0
    jump_cd = data[6] if len(data) > 6 else 0
    gap = row - south

    # Panic jump
    if gap <= 2 and south > 0 and jump_cd == 0 and can_jump(col, row, "NORTH"):
        nxt = (col, row+2)
        if nxt not in reserved and nxt not in occ:
            return "JUMP_NORTH", nxt

    # Proactive jump: jump βόρεια όποτε είναι διαθέσιμο & καθαρό
    if proactive_jump and jump_cd == 0 and can_jump(col, row, "NORTH"):
        nxt = (col, row+2)
        if nxt not in reserved and nxt not in occ:
            return "JUMP_NORTH", nxt

    # Grab crystal αν είναι σε γειτονικό κελί προς βορρά/πλάι (χωρίς detour προς νότο)
    if grab_crystals and crystals and move_cd <= 1:
        for d in ("NORTH", "EAST", "WEST"):
            dc, dr = OFFSETS[d]; nc, nr = col+dc, row+dr
            if (nc, nr) in crystals and can_move(col, row, d):
                if (nc, nr) not in reserved and (nc, nr) not in occ:
                    return d, (nc, nr)

    step = bfs((col, row), [(tc, min(north, row+depth)) for tc in range(width)], depth=depth)
    if not step and jump_cd == 0:
        for d in ("NORTH","EAST","WEST"):
            if can_jump(col, row, d):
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


def make_variant(depth=20, proactive_jump=False, grab_crystals=False):
    def agent(obs, config):
        helpers = make_helpers(obs, config)
        my = helpers[4]; reserved = set(); actions = {}
        crystals = {tuple(map(int,k.split(","))): v for k,v in obs.crystals.items()}
        for uid, data in my.items():
            if data[0] == FACTORY:
                act, res = factory_move(data, obs, config, reserved, helpers,
                                        depth=depth, proactive_jump=proactive_jump,
                                        grab_crystals=grab_crystals, crystals=crystals)
                actions[uid] = act
                if res: reserved.add(res)
            else:
                actions[uid] = "NORTH"
        return actions
    return agent


if __name__ == "__main__":
    agents = {
        "A1 (baseline)":      make_a1,
        "A1-jump (proactive)":lambda: make_variant(proactive_jump=True),
        "A1-crystal (grab)":  lambda: make_variant(grab_crystals=True),
        "A1-deep (depth=30)": lambda: make_variant(depth=30),
        "A1-combo":           lambda: make_variant(depth=30, grab_crystals=True),
    }
    run_tournament(agents, n_games=200)