"""Visible layout priors for comparing Fireball and push routes. No hidden units or traps."""
from dataclasses import dataclass
from functools import lru_cache
import csv
import math

from src.sim.fireball_solver import CSV_BUILDINGS


@lru_cache(maxsize=1)
def building_hp():
    table = {}
    gid = None
    with CSV_BUILDINGS.open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['GlobalID'].isdigit():
                gid = int(row['GlobalID'])
            if gid and row['BuildingLevel'].isdigit() and row['Hitpoints'].isdigit():
                table[gid, int(row['BuildingLevel'])-1] = int(row['Hitpoints'])
    return table


@dataclass(frozen=True)
class Protection:
    centrality: float
    hero_count: int
    tough_count: int
    defense_count: int
    wall_sides: int

    @property
    def exposed(self):
        return not (self.hero_count or self.tough_count or self.wall_sides >= 2)

    def factor(self):
        raw = (.76 + .39*self.centrality + .13*min(3,self.hero_count)
               + .075*min(4,self.tough_count) + .035*min(5,self.defense_count)
               + .10*max(0,self.wall_sides-1))
        return min(1.85, raw * (.78 if self.exposed else 1.0))


def protection(level, visible, defenses, flags, center):
    hp = building_hp()
    tough, walls = set(), []
    for i,b in enumerate(level['buildings']):
        if b['data']==1000010:
            walls.append((b['x']+.5,b['y']+.5))
        elif hp.get((b['data'],b.get('lvl',0)),0)>=4000:
            tough.add(b.get('id',500000000+i))
    defense_ids = {b.uid for b in defenses}
    result = {}
    for b in visible:
        if b.uid not in defense_ids and b.data_id not in (1000014,1000001):
            continue
        xy = b.cx,b.cy
        sides = [0]*4
        for x,y in walls:
            u,v=x-b.cx,y-b.cy
            if max(abs(u),abs(v))<=5.5 and min(abs(u),abs(v))<=b.half_w+1:
                sides[(0 if u>0 else 1) if abs(u)>abs(v) else (2 if v>0 else 3)] += 1
        nearby=[q.uid for q in visible if q.uid!=b.uid and math.hypot(q.cx-b.cx,q.cy-b.cy)<=7.5]
        result[b.uid]=Protection(max(0.,1.-math.dist(center,xy)/22),
                                 sum(math.dist(f,xy)<=9 for f in flags),
                                 sum(uid in tough for uid in nearby),
                                 sum(uid in defense_ids for uid in nearby),
                                 sum(n>=3 for n in sides))
    return result


def route_factor(target, profile, entry, core, firespitter_hits):
    """Sample the corridor along the entry-to-core line, allowing lateral drift."""
    if profile is None:
        return 1.
    scale=profile.factor()
    if profile.exposed and math.dist(entry,(target.cx,target.cy))<11:
        scale*=.60
    if target.data_id==1000089 and target.aim_angle is not None:
        dx,dy=core[0]-entry[0],core[1]-entry[1]
        length=max(1.,math.hypot(dx,dy))
        if not any(firespitter_hits(target,(entry[0]+dx*j/10-dy*off/length,
                                           entry[1]+dy*j/10+dx*off/length))
                   for j in range(11) for off in (0,-2,2)):
            scale*=.25
    return scale
