"""Optional P4.11.2 decisions. All xy pairs are map tiles. Never reads defender inventory."""
import math
from src.skills.gw_protection import GW_KILLER_DEFENSE_SPECS
from src.skills.warden_intercept import HUNTER, OVEN
from src.skills.support_spells import SupportSpellDecision, POISON_SPELL_ID

SPIRIT = 4000152
YETI = 4000053
MINION = 4000084
FURNACE = 4000150
FLINGER = 4000091


def safe_landing(point, base, visible):
    # Keep the cloak when even one high-output structure has immediate reach.
    if any(math.dist(point, (x,y)) <= 10 for did,x,y,_ in visible
           if did in (HUNTER, OVEN, 4000169, 4000170, 4000183) or 28000000<=did<29000000):
        return False
    if any(math.dist(point, anchor) <= 11 for anchor in (*base.hero_flag_xys, base.th_xy)):
        return False
    for b in base.defenses:
        spec = GW_KILLER_DEFENSE_SPECS.get(b.data_id)
        if spec and not b.hidden and math.dist(point, (b.cx,b.cy)) <= spec[0]+.3:
            return False
    return True


def wait_for_impact(now, fired, hp, drop):
    # FB hit around +100 in instant plans. Wait for a fresh post-impact frame
    # if GW has enough headroom. No predicted target or hidden CC required.
    return fired is not None and 0 <= now-fired < 115 and hp >= .72 and drop < .25


def allocate(now, gw, drop, fired, tracks, protected_until):
    """Return a reason for deferral, if any. Keep the existing main-push fallback."""
    if now < protected_until and gw.hp_ratio > .58:
        return "screen_active"
    if wait_for_impact(now, fired, gw.hp_ratio, drop):
        return "fireball_in_flight"
    wave = [d for did,d,*_ in tracks if did==HUNTER and d<=9]
    if any(r[0]==OVEN for r in tracks):
        return None
    # A survivor or two after impact can be handled by GW and his escort.
    if len(wave)<3 and gw.hp_ratio>=.86 and drop<.13 and fired is not None:
        return "light_wave"
    return None


def screen_geometry(gw_xy, hunters, allies, redline):
    """Leave visible baits on the hunter side, cloak from the opposite side."""
    if not hunters or not redline:
        return None
    close = min(hunters,key=lambda p: math.dist(gw_xy,p))
    if math.dist(close,gw_xy)>8.5:
        return None
    # A slightly offset invis must not hide either the attackers or the incoming hunters.
    options=[]
    tiles=[pt for pt in redline if 1.8<=math.dist(pt,gw_xy)<=5.5]
    for i in range(24):
        angle=i*math.pi/12
        center=tuple(max(.15,min(49.85,c+3.0*u)) for c,u in zip(gw_xy,(math.cos(angle),math.sin(angle))))
        if any(math.dist(center,p)<4.65 for p in (*allies,*hunters)):
            continue
        for pt in tiles:
            if math.dist(center,pt)<5.7 or math.dist(pt,close)>8.5:
                continue
            options.append((math.dist(pt,close)+.3*math.dist(pt,gw_xy)-.2*math.dist(pt,center),center,pt))
    if options:
        _,center,pt=min(options)
        return center,pt


def has_enemy_furnace_or_spirits(enemies):
    """True iff any defending Furnace body (4000151) or enemy Firemite (4000152) is alive anywhere on the map."""
    return any(did in (OVEN, SPIRIT) for did, *_ in enemies)


def poison_furnace_before_flinger(enemies, cover=(), now=0, arm_ticks=71, ref_xy=None):
    """Before Flame Flinger deploys, poison any uncovered defending Furnace body (4000151).

    Never wastes Poison on already-deployed Flame Flinger (if Firemites already locked a deployed FF,
    FF is effectively doomed and Poison/Totem rescue is not worth the cost).
    Never targets spawned Firemites (4000152) or friendly Furnace (4000150).
    """
    bodies = [
        (x, y)
        for did, x, y, _ in enemies
        if did == OVEN
        and not any(
            end > now + arm_ticks and math.dist((x, y), pt) <= radius
            for end, pt, radius in cover
        )
    ]
    if not bodies:
        return None
    target_xy = min(bodies, key=lambda p: math.dist(p, ref_xy)) if ref_xy is not None else bodies[0]
    return SupportSpellDecision(POISON_SPELL_ID, target_xy, "gw_poison_flinger_furnace")
