"""Visible defender tracks only. No layout-specific positions or garrison peeking."""
import math
from src.skills.support_spells import SupportSpellDecision, POISON_SPELL_ID, FREEZE_SPELL_ID

HUNTER = 4000082
OVEN = 4000151  # defending body. 4000150 is the attacker, 4000152 a spawned spirit
ARM_TICKS = 71  # command tick to spellFrames active on 19.32.4
HUNTER_RANGE = 3.5


class WardenIntercept:
    def __init__(self):
        self.previous = {}
        self.threats = []
        self.tick = -1
        self.cover = []
        self.hold_until = -1

    def observe(self, tick, gw, gw_id, defenders):
        """Rows are (actor id, defender data, x, y, target actor). Positions in tiles."""
        self.tick = tick
        self.threats = []
        tracks = {}
        if gw and gw.alive and gw_id is not None:
            for uid, did, x, y, target in defenders:
                if did not in (OVEN, HUNTER):
                    continue
                dx, dy = x-gw.tile_x, y-gw.tile_y
                d = math.hypot(dx, dy)
                prev = self.previous.get(uid)
                tracks[uid] = tick, d
                if did == OVEN:
                    # Stationary spawner, usually targetId=-1 even when emitting.
                    if d <= 11:
                        self.threats.append((did, d, x, y, 0.0))
                    continue
                if target > 0 and target != gw_id:
                    continue
                closing = None
                if prev and 0 < tick-prev[0] <= 40:
                    closing = (prev[1]-d)/(tick-prev[0])
                if target != gw_id and d > 3.8 and (closing is None or closing < .012):
                    continue
                if d > 3.8 and closing is not None and closing < -.01:
                    continue
                # Approximate relative speed in tiles per tick, bounded against
                # discontinuities on recall. A target lock alone isn't a shot.
                speed = min(.085, max(.015, closing if closing is not None else .047))
                if d <= 10:
                    self.threats.append((did, d, x, y, speed))
        self.previous = tracks

    def add_zone(self, spell, tick, xy):
        # Conservative central area only. Includes the activation delay so a
        # queued second spell cannot overlap a pending poison on the same path.
        # The TH19 poison zone was still active 877+ ticks after activation.
        # Freeze is a pulse, not a lingering obstacle for future arrivals.
        life, radius = (860, 3.75) if spell == POISON_SPELL_ID else (0, 3.2)
        self.cover.append((tick+ARM_TICKS+life, xy, radius))

    def decide(self, now, gw, poison, freeze, latency=5):
        if not gw or not gw.alive or now != self.tick or not (poison or freeze):
            return None
        ovens, hunters = [], []
        for did, d, x, y, speed in self.threats:
            if did == OVEN:
                if poison:
                    ovens.append((d, (x,y)))
                continue
            # Trigger when the hunter will be entering range as the zone arms.
            window = HUNTER_RANGE + speed * (ARM_TICKS+latency+16) + .2
            # After an earlier poison, save the push freeze unless the
            # uncovered hunter actually reaches the Warden.
            if not poison and self.cover:
                window = min(window, 4.25)
            if d > window:
                self.hold_until = now+32
                continue
            a = min(d, 3.1) / max(d, 1e-6)
            intercept = (gw.tile_x + a*(x-gw.tile_x), gw.tile_y + a*(y-gw.tile_y))
            if any(end > now+ARM_TICKS+latency and math.dist(intercept,pt)<=radius
                   for end,pt,radius in self.cover):
                continue
            hunters.append((d, intercept, (x,y)))
        if not hunters and not ovens:
            return None
        self.hold_until = now+32
        if poison and ovens:
            # Keep the actual furnace at the center whenever it can cover both.
            best = min(ovens, key=lambda o: (-sum(math.dist(o[1],h[1])<=3.75 for h in hunters), o[0]))
            if not hunters or all(math.dist(best[1],h[1])<=3.75 for h in hunters):
                return SupportSpellDecision(POISON_SPELL_ID,best[1],"gw_poison_furnace")
        if not hunters or not (poison or freeze):
            return None
        radius = 3.75 if poison else 3.2
        # Select a point on an incoming path. Avoid a centroid between two
        # opposite groups which may hit neither when the spell takes effect.
        best = min(hunters, key=lambda h: (-sum(math.dist(h[1],o[1])<=radius for o in hunters),h[0]))
        return SupportSpellDecision(POISON_SPELL_ID if poison else FREEZE_SPELL_ID, best[1],
                                    "gw_poison_hunters" if poison else "gw_freeze_hunters")
