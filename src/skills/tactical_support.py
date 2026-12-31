"""Opt-in P4.11.10 decisions from current observations only. Positions in tiles."""
from math import dist, hypot

from src.sim.garrison import TROOPS
from src.skills.flame_flinger import assess_ff_corner_threats, compute_ff_standoff_points
from src.planning.macro_plan import GROUND_RANGES, _firespitter_hits_point

HOUSING = {d: h for h, _, d in TROOPS.values()}
DANGER = {**dict.fromkeys(HOUSING, 12), 4000151: 16, 4000152: 13, 4000169: 15}


def edge(base):
    for k in range(50):
        for x, y in ((k, 0), (0, k), (k, 49), (49, k)):
            if base.deployable[y][x]:
                yield x+.5, y+.5


def mobile_threats(point, defenses, enemies, guardians):
    stand, _ = compute_ff_standoff_points(point, defenses)
    found = set()
    for did, x, y, _ in enemies:
        radius = DANGER.get(did, 10 if did in guardians or 28000000 <= did < 29000000 else 0)
        if min(dist(point, (x,y)), dist(stand, (x,y))) < radius:
            found.add(did)
    return sorted(found)


def fallback_ff(base, origin, defenses, enemies, guardians, gw, push, strict=True):
    vis = {b.uid:b for b in base.visible_buildings}
    options = []
    for p in edge(base):
        if gw and dist(p,gw) < (21 if strict else 11):
            continue
        if mobile_threats(p, defenses, enemies, guardians):
            continue
        r = assess_ff_corner_threats(p, defenses, GROUND_RANGES, vis_by_uid=vis,
                                     firespitter_hits_fn=_firespitter_hits_point)
        if strict and any(b.hp>0 and not b.hidden and dist(p,(b.cx,b.cy))<12.0 for b in defenses):
            continue
        if r.immediate_killers or (strict and (r.xbow_threats or r.mortar_threats)):
            continue
        if any(b.data_id==1000001 and min(dist(pt,(b.cx,b.cy)) for pt in (p,r.ff_stand))<14
               for b in vis.values()):
            continue
        if base.cc_xy and min(dist(pt,base.cc_xy) for pt in (p,r.ff_stand)) < 13:
            continue
        cost = 14*len(r.advance_killers) + dist(origin,p) + .7*dist(p,r.ff_stand)
        if push:
            cost += abs(dist(p,push)-20)*.55
        options.append((cost,p))
    return min(options, default=(0,None))[1]


def flank(base, heroes, ids, trail, targets, buildings, old, previous):
    """Avoid retracing a cleared lane. Prefer a living outer target ahead of AQ/DD."""
    if previous is None:
        return None
    lead = next((hid for hid in ids if hid in heroes and heroes[hid].alive), None)
    if lead is None or not trail.get(lead):
        return None
    unit = heroes[lead]
    x,y = unit.tile_x, unit.tile_y
    _, ox,oy = trail[lead][0]
    dx,dy = x-ox,y-oy
    goal = next((b for b in buildings if b.uid == targets.get(lead)), None)
    if hypot(dx,dy) < .75 and goal:
        dx,dy = goal.cx-x, goal.cy-y
    if hypot(dx,dy) < .75:
        return None
    norm = hypot(dx,dy)
    dx,dy = dx/norm,dy/norm
    # After a repeated drop prefer the adjacent side already reached by the queen.
    turn = dist(old,previous)<7 and min(x,50-x,y,50-y)<10
    if dist(old,previous)>7 and (old[0]-x)*dx+(old[1]-y)*dy>1:
        return None
    outer = [b for b in buildings if b.data_id != 1000010 and
             min(b.cx,b.cy,50-b.cx,50-b.cy) <= 9 and b is not goal]
    options = []
    for p in edge(base):
        if dist(p,previous)<9 or not 8 <= dist(p,(x,y)) <= 22:
            continue
        near = [b for b in outer if dist(p,(b.cx,b.cy)) <= 9]
        if not near:
            continue
        b = min(near, key=lambda u:dist(p,(u.cx,u.cy)))
        advance = (b.cx-x)*dx+(b.cy-y)*dy
        if turn:
            if min(x,50-x) < min(y,50-y):
                advance = (b.cy-y) * (1 if y<25 else -1)
                if abs(p[0]-x)>10:
                    continue
            else:
                advance = (b.cx-x) * (1 if x<25 else -1)
                if abs(p[1]-y)>10:
                    continue
        if advance<3:
            continue
        risk = sum(dist(p,(u.cx,u.cy)) <= GROUND_RANGES.get(u.data_id,0) for u in buildings)
        score = (.6*len(near) - .5*abs(advance-13) - .5*dist(p,(b.cx,b.cy))
                 - 1.8*max(0,risk-1) - .12*dist(p,(x,y)))
        options.append((score,p,b.uid))
    return max(options) if options else None


class Locks:
    def __init__(self, base):
        self.towers = {b.uid:b for b in base.visible_buildings
                       if b.data_id == 1000027 and b.attack_mode is False}
        self.links = {}
        self.saved = False
        self.max_lock = 0

    def observe(self, frames):
        for tick, rows in frames:
            active = {}
            for uid, target, *_ in rows:
                if uid in self.towers:
                    key = uid,target
                    active[key] = (self.links.get(key,(tick,))[0], tick)
            self.links = active
            for start,end in active.values():
                self.max_lock = max(self.max_lock,end-start)

    def rescue(self, now, heroes, actors, skip, targets, buildings):
        for (uid,aid), (start,end) in sorted(self.links.items(),key=lambda e:e[1][0]):
            if now-end>8 or end-start<185:
                continue
            hid = next((k for k,v in actors.items() if v==aid),None)
            if hid in skip or hid not in heroes:
                continue
            h = heroes[hid]
            x,y = h.tile_x,h.tile_y
            target = next((b for b in buildings if b.uid==targets.get(hid)),self.towers[uid])
            tower = self.towers[uid]
            dx,dy = x-target.cx,y-target.cy
            length = hypot(dx,dy)
            if length < 1:
                continue
            offset = max(0,4.5-length)
            p = x+offset*dx/length,y+offset*dy/length
            if dist(p,(tower.cx,tower.cy))>4.1 and all(.1<=v<=49.9 for v in p):
                return hid,uid,p,end-start


def pull_point(base, gw, healers, defenses, enemies, ff, allies, retry=False):
    if not gw or not gw.alive or gw.hp_ratio<.78 or len(healers)<3:
        return None
    center = base.cc_xy
    g = gw.tile_x,gw.tile_y
    if not center or dist(center,g)>27 or dist(center,g)<12:
        return None
    if not any(dist(g,p)<15 for p in allies):
        return None
    if any(dist(g,(x,y))<11 for did,x,y,_ in enemies if did>=28000000 or did in (4000082,4000151,4000152) or (not retry and did in HOUSING)):
        return None
    covering = [b for b in defenses if not b.hidden and b.hp>0 and
                dist(g,(b.cx,b.cy))<=GROUND_RANGES.get(b.data_id,0)+.5]
    if len(covering)>2 or any(b.data_id in (1000027,1000077,1000086) for b in covering):
        return None
    spots = [p for p in edge(base) if dist(center,p)<=11.5 and dist(p,g)<=17
             and (not ff or min(dist(ff,p),dist(ff,center))>=16)]
    return min(spots,key=lambda p:dist(g,p)+sum(4 for b in defenses if b.hp>0 and not b.hidden and dist(p,(b.cx,b.cy))<GROUND_RANGES.get(b.data_id,0)),default=None)
