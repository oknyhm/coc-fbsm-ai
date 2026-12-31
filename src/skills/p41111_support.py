"""P4.11.11 opt-in changes. Read only observable troop state and remaining orders."""
from math import dist
from src.planning.macro_plan import GROUND_RANGES
from src.skills.tactical_support import HOUSING

ARCHER, WB = 4000001, 4000004


def next_bait(queue, roles, cancelled, mixed, step):
    archers, breakers = [], []
    for _,idx,cmd,_ in queue:
        if idx in cancelled or cmd['ct'] != 7962:
            continue
        if roles.get(idx)=='ff_trash_snipe' and cmd['c'].get('d')==ARCHER:
            archers.append(idx)
        if roles.get(idx)=='bk_wb' and cmd['c'].get('d')==WB:
            breakers.append(idx)
    if mixed and len(breakers)>2 and (step%2==1 or not archers):
        return breakers[-1],WB
    if archers:
        return archers[0],ARCHER
    return None


def cover_ok(gw,healers,helpers,enemies,defenses,locks):
    if not gw or not gw.alive or gw.hp_ratio<.72 or len(healers)<3 or locks:
        return False
    p=gw.tile_x,gw.tile_y
    if not any(dist(p,a)<15 for a in helpers):
        return False
    if any((d in (4000082,4000151,4000152) or d>=28000000) and dist(p,(x,y))<10
           for d,x,y,_ in enemies):
        return False
    fire=[b for b in defenses if b.hp>0 and not b.hidden and
          dist(p,(b.cx,b.cy))<=GROUND_RANGES.get(b.data_id,0)+.5]
    return len(fire)<=2 and not any(b.data_id in (1000027,1000077,1000086) for b in fire)


def reschedule_squad(queue, roles, offset):
    for q in queue:
        if roles.get(q[1])=='late_cleanup_barcher':
            q[0]=max(0,q[0]+offset)
    queue.sort(key=lambda q:q[0])


def safe_to_reserve(gw, towers, hp, drop, healers):
    if drop>.15 or gw.hp_ratio<.60 or len(healers)<4:
        return False
    return any(hp.get(uid,0)>0 and dist((gw.tile_x,gw.tile_y),(t.cx,t.cy))<=16
               for uid,t in towers.items())
