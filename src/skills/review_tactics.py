"""P4.11.6 experimental tactical choices. Only observations and existing inventory."""
import math
from src.sim.fireball_solver import INVIS_RADIUS

MELEE_HH = {28000000,28000004,28000007}
LOGGER = 4000183
SMASHER = 4000170


def offset_warden_cloak(gw, original, enemies, target=None):
    """Cover the Warden while keeping melee defenders targetable. Never cast off map."""
    center = (gw.tile_x, gw.tile_y)
    avoid = [(x, y) for did, x, y, _ in enemies if 28000000 <= did < 29000000]
    if target is not None:
        avoid.append((target.cx, target.cy))
    def clear(p):
        return all(math.dist(p, q) >= INVIS_RADIUS + .55 for q in avoid)
    if clear(original):
        return original
    for radius in (1.5, 2.5, 3.15):
        options = []
        for i in range(24):
            a = math.tau*i/24
            pt = (center[0]+radius*math.cos(a), center[1]+radius*math.sin(a))
            if all(.1 <= v <= 49.9 for v in pt) and clear(pt):
                options.append(pt)
        if options:
            return max(options, key=lambda p: min(math.dist(p,q) for q in avoid))
    return None


def clear_killer(point, defenses, base, attempted, spare):
    """Use one bounded balloon pair per exposed killer, then reassess actual HP."""
    from src.skills.flame_flinger import assess_ff_corner_threats
    from src.planning.macro_plan import GROUND_RANGES, nearest_redline_tile_for_defense
    if spare < 2 or len(attempted)>=2:
        return None
    live=[b for b in defenses if b.hp>0 and not b.hidden]
    threats=assess_ff_corner_threats(point,live,GROUND_RANGES,
        vis_by_uid={b.uid:b for b in base.visible_buildings})
    for b in threats.immediate_killers:
        if b.data_id not in (1000013,1000021) or b.uid in attempted:
            continue
        x,y,n=nearest_redline_tile_for_defense(b,live,base.deployable,redline_tiles=base.redline_tiles)
        if not n and math.hypot(x-b.cx,y-b.cy)<=10.5:
            return b.uid,(x,y)
    return None


def prepare_breakers(queue, roles, cancelled):
    """Move the existing King pre-wave behind the first ice tank. Keep the probe."""
    tanks=[q for q in queue if q[1] not in cancelled and q[2]['ct']==7962 and q[2]['c'].get('d')==4000058]
    queen=next((q for q in queue if q[2]['ct']==7731 and q[2]['c'].get('d')==28000001),None)
    if not queen or not tanks:
        return
    tanks.sort(key=lambda q:q[0])
    wave=[q for q in queue if q[1] not in cancelled and roles.get(q[1])=='bk_wb'
          and q[2]['c'].get('d')==4000004]
    for j,q in enumerate(wave):
        q[0]=max(tanks[0][0]+72,queen[0]+90)+j*12
    queue.sort(key=lambda q:q[0])


def breaker_xy(live, deployed, grid):
    from src.planning.macro_plan import snap_to_deployable
    if not deployed:
        return None
    queen=live.get(28000001)
    if not queen or not queen.alive:
        return deployed[0]
    xy=(queen.tile_x,queen.tile_y)
    closest=min(deployed,key=lambda p:math.dist(p,xy))
    if math.dist(closest,xy)>8:
        return snap_to_deployable(*xy,grid)
    return closest


def select_aq_wall_breach(live_heroes, ice_drops, live_walls, alive_defenses, th_xy, grid):
    """Smart wall-aware breach point for Archer Queen + Ice Golems (never for Stick-Horse BK!).

    Native TH19 proof: 1 Wall Breaker deals 8,720 dmg to a 15,000 HP wall (0 breaks);
    2 Wall Breakers deal 17,440 dmg (cleanly breaks 3 adjacent wall tiles).
    Returns a deployable `(x, y)` ONLY when an intact wall segment actually lies between
    live AQ / Ice Golem drop and the nearest alive building/TH; returns None if open!
    """
    from src.planning.macro_plan import snap_to_deployable
    queen = live_heroes.get(28000001)
    anchor = (queen.tile_x, queen.tile_y) if (queen and queen.alive) else (ice_drops[0] if ice_drops else None)
    if anchor is None or not live_walls:
        return None
    ax, ay = anchor
    # Find target direction toward nearest alive defense (or TH)
    live_d = [b for b in alive_defenses if b.hp > 0 and not b.hidden]
    if live_d:
        tgt = min(live_d, key=lambda b: math.hypot(b.cx - ax, b.cy - ay))
        tx, ty = tgt.cx, tgt.cy
    else:
        tx, ty = th_xy
    dx, dy = tx - ax, ty - ay
    dist_t = math.hypot(dx, dy)
    if dist_t < 1.5:
        return None
    ux, uy = dx / dist_t, dy / dist_t
    # Check if any intact wall tile sits inside a forward corridor (1.0..10.5t ahead, lateral <= 3.5t)
    blocking = []
    for wx, wy in live_walls:
        rx, ry = wx - ax, wy - ay
        proj = rx * ux + ry * uy
        if 1.0 <= proj <= min(10.5, dist_t + 1.0):
            lat = abs(rx * uy - ry * ux)
            if lat <= 3.5:
                blocking.append((proj + 0.5 * lat, wx, wy))
    if not blocking:
        return None
    _, bx, by = min(blocking)
    # Prefer the closest Ice Golem drop if aligned within 7t of the blocking wall; else snap near AQ/wall ray
    if ice_drops:
        near_ig = min(ice_drops, key=lambda p: math.hypot(p[0] - bx, p[1] - by))
        if math.hypot(near_ig[0] - bx, near_ig[1] - by) <= 7.5:
            return near_ig
    return snap_to_deployable(ax, ay, grid)


def hold_melee_hunter(gw, enemies):
    """Wait until a melee target is committed, not merely passing the Warden."""
    if not gw or not gw.alive:
        return False
    choices=[(not lock,math.hypot(gw.tile_x-x,gw.tile_y-y),did)
             for did,x,y,hp,lock in enemies if hp and 28000000<=did<29000000]
    if not choices:
        return False
    free,d,hero=min(choices)
    return hero in MELEE_HH and d>(4.5 if free else 6.0)


def rescue_invis(heroes,history,now,targets,buildings,excluded):
    """Avoid concealing the target of any currently attacking push hero."""
    points=[]
    candidates=[]
    for hid in (28000007,28000001,28000000):
        h=heroes.get(hid)
        if not h or not h.alive:
            continue
        target=targets.get(hid,0)
        if target in buildings:
            points.append(buildings[target])
        if hid in excluded or target not in buildings:
            continue
        prior=[hp for t,hp in history.get(hid,()) if 0<now-t<=64]
        drop=max(prior+[h.hp_ratio])-h.hp_ratio
        if (h.hp_ratio<=.28 and drop>.025) or (h.hp_ratio<=.55 and drop>=.18):
            candidates.append((h.hp_ratio-drop, hid, h))
    for _,hid,h in sorted(candidates,key=lambda a:a[0]):
        for rad in (0,1.5,2.5,3.1):
            for angle in range(0,360,30):
                x=h.tile_x+rad*math.cos(math.radians(angle))
                y=h.tile_y+rad*math.sin(math.radians(angle))
                if not (0<=x<50 and 0<=y<50):
                    continue
                if all(math.hypot(x-b.cx,y-b.cy)>INVIS_RADIUS+b.half_w+.25 for b in points):
                    return hid,(x,y)
    return None


def guardian_decoy(heroes,enemies,th_down,gw_id):
    """Only use the existing totem against a Guardian engaging the push."""
    for did,x,y,target in enemies:
        if did==LOGGER:
            hero=heroes.get(28000002)
            if not hero or not hero.alive or not gw_id or target!=gw_id:
                continue
        elif did==SMASHER and th_down and target>0:
            hero=min((h for h in heroes.values() if h.alive),
                     key=lambda h:math.hypot(x-h.tile_x,y-h.tile_y),default=None)
            if not hero:
                continue
        else:
            continue
        if math.hypot(x-hero.tile_x,y-hero.tile_y)<=11:
            # Offset to the side of the firing line so a log does not hit both.
            dx,dy=hero.tile_x-x,hero.tile_y-y
            norm=max(1,math.hypot(dx,dy))
            return did, (min(49.5,max(.5,x+1.6*dy/norm)),min(49.5,max(.5,y-1.6*dx/norm)))
    return None


def decide_smasher_counterplay(
    live_heroes,
    live_enemies,
    th_destroyed: bool,
    *,
    poison_left: int,
    totem_left: int,
    freeze_left: int,
    smasher_already_poisoned: bool = False,
    early_decoy: bool = False,
):
    """Dedicated TH19 Smasher (4000170) counterplay (especially enraged post-TH!).

    User rule: Smasher enrages after Town Hall is destroyed and deals massive burst damage to
    the main push. Use Poison (slow enraged DPS), lateral Totem decoy (soak enraged swings away
    from AQ/BK/DD), and emergency Freeze if Totem is already gone and a hero is taking heavy hits.
    Returns `(spell_id, (cast_x, cast_y), reason)` or None.
    """
    from src.skills.support_spells import FREEZE_SPELL_ID, POISON_SPELL_ID, TOTEM_SPELL_ID

    smashers = [(x, y, target) for did, x, y, target in live_enemies if did == SMASHER]
    if not smashers:
        return None
    push_heroes = [
        h for hid, h in live_heroes.items()
        if h is not None and h.alive and hid in (28000000, 28000001, 28000007, 28000002)
    ]
    if not push_heroes:
        return None
    sx, sy, stgt = smashers[0]
    nearest_h = min(push_heroes, key=lambda h: math.hypot(h.tile_x - sx, h.tile_y - sy))
    d_hero = math.hypot(nearest_h.tile_x - sx, nearest_h.tile_y - sy)
    if early_decoy and totem_left and d_hero <= (9.0 if th_destroyed else 5.0):
        # Use a short lateral offset before first contact. Keep the hero out of the swing line.
        dx, dy = nearest_h.tile_x - sx, nearest_h.tile_y - sy
        norm = max(.5, d_hero)
        point = (sx + (.25*dx+.75*dy)/norm, sy + (.25*dy-.75*dx)/norm)
        tag = "smasher_enraged_totem" if th_destroyed else "smasher_precontact_totem"
        return TOTEM_SPELL_ID, tuple(min(49.9,max(.1,v)) for v in point), tag
    if d_hero > 8.5 and stgt <= 0:
        return None

    # 1. Post-TH ENRAGED Smasher: lateral Totem decoy immediately pulls enraged swings off AQ/BK/DD!
    if th_destroyed and totem_left > 0 and d_hero <= 8.0:
        dx, dy = nearest_h.tile_x - sx, nearest_h.tile_y - sy
        norm = max(0.5, math.hypot(dx, dy))
        # Drop Totem 1.6t in front of Smasher toward our hero + 1.2t lateral so splash misses hero!
        tx = min(49.5, max(0.5, sx + 1.4 * dx / norm + 1.2 * dy / norm))
        ty = min(49.5, max(0.5, sy + 1.4 * dy / norm - 1.2 * dx / norm))
        return (TOTEM_SPELL_ID, (round(tx, 2), round(ty, 2)), "smasher_enraged_totem")

    # 2. Poison Smasher (cuts attack speed & move speed; especially critical post-TH or during push engagement!)
    if poison_left > 0 and not smasher_already_poisoned and (th_destroyed or d_hero <= 6.5):
        return (POISON_SPELL_ID, (round(sx, 2), round(sy, 2)), "smasher_enraged_poison" if th_destroyed else "smasher_push_poison")

    # 3. Emergency Freeze on enraged Smasher ONLY if Totem is already gone and a hero is taking real hits!
    if th_destroyed and freeze_left > 0 and totem_left == 0 and d_hero <= 4.8 and nearest_h.hp_ratio <= 0.72:
        return (FREEZE_SPELL_ID, (round(sx, 2), round(sy, 2)), "smasher_enraged_freeze")

    return None
