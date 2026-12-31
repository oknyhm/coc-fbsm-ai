"""Local, observation-only interventions for the generated macro-plan simulator."""
from dataclasses import replace
from math import dist, hypot
from src.planning.macro_plan import (
    _building_edge_dist, _safe_furnace_tiles, _snipe_weight, aim_giant_arrow_for_target,
)

TH = 1000001
# 32 subtiles is intentionally wider than the empirical model's point jitter.
PROBES = [(0, 0)] + [(x/16, y/16) for x in (-1,0,1) for y in (-1,0,1) if x or y]


def transfer_due(now, fired, queen_tick, queen, corner, gw, invisible, lead=1520):
    """Only speed up a planned transfer when it can clear the Queen's flank."""
    return bool(gw and gw.alive and not invisible and fired is not None and
                queen and corner and now >= fired + 420 and
                650 <= queen_tick - now <= lead and dist(queen, corner) <= 17 and
                dist((gw.tile_x,gw.tile_y),queen) > 21)


def wound(live,hp):
    return next((b for b in live if b.data_id == TH and 0 < hp.get(b.uid,0) <= 3200), None)


def local_step(point, offset, grid, live):
    """Allow a tuned step only inside the same legal tile and nearest-anchor region."""
    if not live or not any(offset) or hypot(*offset)>32:
        return None
    pt=tuple(a+d/512 for a,d in zip(point,offset))
    x,y=pt
    if not (0<=y<len(grid) and 0<=x<len(grid[int(y)]) and grid[int(y)][int(x)]):
        return None
    if tuple(map(int,point))!=tuple(map(int,pt)):
        return None
    anchor=min(live,key=lambda b:_building_edge_dist(b,*point))
    if any(min(live,key=lambda b:_building_edge_dist(b,x+dx,y+dy)) is not anchor for dx,dy in PROBES):
        return None
    return pt


def furnace_finish(base,live,hp,enemies):
    """Only redirect an existing furnace if the exposed hall wins first lock."""
    hall = wound(live,hp)
    if not hall:
        return None
    alive = replace(base, defenses=tuple(b for b in base.defenses if hp.get(b.uid,1)>0))
    blockers = [b for b in live if b.uid!=hall.uid]
    for p in sorted(_safe_furnace_tiles(alive),key=lambda p:dist(p,base.th_xy)):
        if dist(p,base.th_xy)>20:
            break
        if any(dist(p,(x,y))<12 for _,x,y,_ in enemies):
            continue
        d = _building_edge_dist(hall,*p)
        if all(_building_edge_dist(b,*p)>d+.5 for b in blockers):
            return p
    return None


def arrow_point(point,grid,live,targets,eq,hp,enemies,*,robust,finish,
                damage_limit=3200, repair_only=False):
    """Score worst ray clearance, including the drop tile and nearest lock at each probe."""
    hall = wound(live,hp) if finish else None
    if hall and hp[hall.uid] > damage_limit:
        hall = None
    if not live or (not robust and not hall):
        return None
    wanted = list(targets)
    if hall and hall not in wanted:
        wanted.append(hall)
    if not wanted:
        return None
    pool = [b for b in live if _building_edge_dist(b,*point)<19]
    if not pool:
        return None
    weights = [(b, (50 if b is hall else max(1,_snipe_weight(b)) +
                      (12 if eq and dist((b.cx,b.cy),eq)<=5.2 else 0))) for b in wanted]

    def score(p,require_hall=False):
        # Evaluating each perturbation separately allows a competing building to steal lock.
        values=[]
        uids=[]
        for dx,dy in PROBES:
            x,y=p[0]+dx,p[1]+dy
            if not (0<=y<len(grid) and 0<=x<len(grid[int(y)]) and grid[int(y)][int(x)]):
                return None
            a=min(pool,key=lambda b:_building_edge_dist(b,x,y))
            edge=_building_edge_dist(a,x,y)
            if edge>7.5 or any(hypot(ex-x,ey-y)<=edge+0.7 for _,ex,ey,_ in enemies):
                return None
            ux,uy=a.cx-x,a.cy-y
            n=hypot(ux,uy)
            if n<.2:
                return None
            uids.append(a.uid)
            s=0
            hit_hall=False
            for b,w in weights:
                vx,vy=b.cx-x,b.cy-y
                if vx*ux+vy*uy<=0:
                    continue
                slack=b.half_w+.50-abs(vx*uy-vy*ux)/n
                if slack>=0:
                    s+=w+min(1,slack)
                    hit_hall |= b is hall
            if require_hall and not hit_hall:
                return None
            values.append(s)
        if len(set(uids))>1:
            return None
        return min(values)+.12*sum(values)/len(values),uids[0]

    old=score(point)
    old_value=old[0] if old else 0.
    best=old_value
    change=None
    def consider(p,mode):
        nonlocal best,change
        val=score(p,require_hall=mode=="arrow_finish")
        if not val:
            return
        value=val[0]-dist(point,p)*.3
        if value>max(best,old_value+.20):
            best=value
            change=(p, mode, val[1], round(old_value,2), round(best,2))

    if robust and (not repair_only or old_value==0):
        for step in (.0625,.1875,.375):
            for dx,dy in ((0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,-1),(1,-1),(-1,1)):
                consider((point[0]+step*dx,point[1]+step*dy),"arrow_margin")
    if hall and best<50:
        for p,_,_ in aim_giant_arrow_for_target((hall.cx,hall.cy),live,grid,min_anchor_margin=.55,max_candidates=80):
            if dist(p,point)<=6:
                # Do not redirect to a new lane without a full 9-point hall hit.
                prev=change,best
                consider(p,"arrow_finish")
                if best<50:
                    change,best=prev
    return change
