"""Closed-loop follow-up for generated macro plans. Never rewrite a recorded replay."""

from dataclasses import replace
import math

from src.planning.macro_plan import (
    ARCHER_QUEEN_ID,
    DRAGON_DUKE_ID,
    GRAND_WARDEN_ID,
    DRUID_ID,
    FURNACE_ID,
    ROCKET_BALLOON_ID,
    SUBTILE_SCALE,
    _warden_support,
)


def segment_distance(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    t = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / max(1e-8, dx * dx + dy * dy)
    t = max(0, min(1, t))
    return math.dist(point, (start[0] + t * dx, start[1] + t * dy))


class LaneSupport:
    def __init__(self, lane, base, attacker, plan, cancelled):
        self.base = base
        self.focus_push = False
        self.screen_zone = None
        self.center = lane["center"]
        self.blast = lane["blast"]
        self.aq_anchor_xy = lane.get("aq_anchor_xy")
        self.t_aq_tick = int(lane.get("t_aq_tick", 0) or 0)
        cap = {u["id"]: u["cnt"] for u in attacker.get("units", [])}
        reserve_recall = bool(lane.get("reserve_recall_oven", False))
        roles = lane.get("roles") or {}
        furnace_idxs = [i for i, e in enumerate(plan) if e["ct"] == 7962 and e["c"].get("d") == FURNACE_ID]
        # Preserve recall_furnace STRICTLY by role (even when opening Furnace #1 was omitted!)
        # falling back to last Furnace only when roles metadata is absent and >=2 Furnaces exist.
        keep_oven_idxs = {
            i for i in furnace_idxs
            if reserve_recall and roles.get(i) == "recall_furnace"
        }
        if reserve_recall and not keep_oven_idxs and not roles and len(furnace_idxs) >= 2:
            keep_oven_idxs = {furnace_idxs[-1]}
        self.ovens = max(0, cap.get(FURNACE_ID, 0) - len(keep_oven_idxs))
        self.balloons = cap.get(ROCKET_BALLOON_ID, 0)
        self.druids = {}
        self.next_oven = self.next_wave = 0
        self.oven_spots = []
        self.last_target = None
        self.lure_used = False
        self.air_pairs = set()
        self.walls = [(b.get("id"), (b["x"] + 0.5, b["y"] + 0.5)) for b in lane.get("walls", ())]
        self.wall_cache = {}
        self.last_hero_xy = None
        for i, e in enumerate(plan):
            if e["ct"] != 7962:
                continue
            did = e["c"].get("d")
            if did == DRUID_ID:
                self.druids[i] = DRAGON_DUKE_ID if self.druids else ARCHER_QUEEN_ID
            elif did == FURNACE_ID and i not in keep_oven_idxs:
                cancelled.add(i)
            elif did == ROCKET_BALLOON_ID:
                if e["c"]["base"]["t"] >= lane["push"]:
                    cancelled.add(i)
                else:
                    self.balloons -= 1

    def due(self, now, state, dash):
        start = state.hero_deploy_ticks.get(GRAND_WARDEN_ID)
        walk = (
            self.ovens
            and not state.recall_done
            and start is not None
            and 250 <= now - start <= 3100
            and now >= self.next_oven
        )
        wave = self.balloons >= 1 and dash > 0 and dash <= now <= dash + 4800 and now >= self.next_wave
        return walk or wave

    def pick_wave(self, defenses, hp, hero_points, duke_xy, can_cover_duke, *, allow_secondary):
        """Predict first lock from surviving defenses. A predicted lure is not a confirmed lock."""
        live = [b for b in defenses if b.hp > 0 and not b.hidden]
        if not live or not hero_points or self.balloons <= 0:
            return None
        mono = next(
            (
                b
                for b in live
                if b.data_id == 1000077 and min(math.dist(pt, (b.cx, b.cy)) for pt in hero_points) <= 15
            ),
            None,
        )
        air = {
            b.uid
            for b in live
            if can_cover_duke and b.data_id == 1000012 and math.dist(duke_xy, (b.cx, b.cy)) <= 18
        }
        options = []
        for pt in self.base.redline_tiles:
            # Only launch through a clear first lock. A tied front defense is unsafe.
            first = second = float("inf")
            target = None
            for b in live:
                d = (b.cx - pt[0]) ** 2 + (b.cy - pt[1]) ** 2
                if d < first:
                    first, second, target = d, first, b
                elif d < second:
                    second = d
            flight = math.sqrt(first)
            if flight > 15 or math.sqrt(second) < flight + 0.35:
                continue
            xy = target.cx, target.cy
            if target.data_id == 1000012:
                if target.uid in air and self.balloons >= 2 and target.uid not in self.air_pairs:
                    options.append((0, flight + 0.5 * math.dist(duke_xy, xy), pt, target, 2, "air_pair"))
                continue
            if target is mono:
                if target.uid != self.last_target:
                    options.append((0, flight, pt, target, min(3, self.balloons), "monolith_direct"))
                continue
            if target.data_id in (1000008, 1000085, 1000028, 1000072):
                continue
            if mono and not self.lure_used:
                # Cross the Monolith's range before hitting a different front building.
                distance = segment_distance((mono.cx, mono.cy), pt, xy)
                if distance <= 10.5:
                    options.append((1, distance + 0.5 * flight, pt, target, 1, "monolith_lure"))
            if not allow_secondary or target.uid == self.last_target:
                continue
            near = min(hero_points, key=lambda p: math.dist(p, xy))
            if math.dist(near, xy) > 18:
                continue
            if target.uid not in self.wall_cache:
                self.wall_cache[target.uid] = [(uid, w) for uid, w in self.walls if math.dist(w, xy) <= 14]
            if not any(
                hp.get(uid, 1) > 0 and segment_distance(w, near, xy) <= 0.72
                for uid, w in self.wall_cache[target.uid]
            ):
                continue
            reserve = 2 if air - self.air_pairs else 0
            count = min(3, self.balloons - reserve)
            if count >= 2:
                options.append((2, flight + 0.5 * math.dist(near, xy), pt, target, count, "behind_wall"))
        if not options:
            return None
        return min(options, key=lambda row: row[:3])[2:]

    def update(self, now, state, heroes, enemies, hp, dash, schedule, events, *, revives_left):
        if not self.due(now, state, dash):
            return

        def emit(did, pt, offset=0):
            x, y = (round(v * SUBTILE_SCALE) for v in pt)
            schedule(
                now + offset,
                {"ct": 7962, "c": {"base": {"t": now + offset}, "d": did, "x": x, "y": y}},
                "lane_support",
                with_pan=False,
            )

        if dash > 0 and now >= dash:
            self.ovens = 0
            self.next_wave = now + 130
            dd, aq = heroes.get(DRAGON_DUKE_ID), heroes.get(ARCHER_QUEEN_ID)
            if dd or aq:
                self.last_hero_xy = (dd.tile_x, dd.tile_y) if dd else (aq.tile_x, aq.tile_y)
            anchor = self.last_hero_xy or self.center
            duke = (dd.tile_x, dd.tile_y) if dd else anchor
            positions = [(h.tile_x, h.tile_y) for h in heroes.values() if h.alive]
            if self.focus_push and (dd or aq):
                # A Warden still walking his original edge must not pull the
                # main wave's rockets away from the Queen/Duke corridor.
                core = [(h.tile_x,h.tile_y) for h in (dd,aq) if h and h.alive]
                if core:
                    positions = [p for p in positions if any(math.dist(p,c)<=14 for c in core)]
            choice = self.pick_wave(
                state.defenses,
                hp,
                positions,
                duke,
                bool(dd and dd.alive) or revives_left > 0,
                allow_secondary=now - dash >= 320,
            )
            if choice is None:
                return
            pt, target, count, role = choice
            if role == "monolith_lure":
                self.lure_used = True
            elif role == "air_pair":
                self.air_pairs.add(target.uid)
            for k in range(count):
                emit(ROCKET_BALLOON_ID, pt, 10 * k)
            self.balloons -= count
            self.last_target = target.uid
            self.next_wave = now + (90 if role == "monolith_lure" else 180)
            events.append(
                dict(
                    event="balloon_wave",
                    tick=now,
                    count=count,
                    xy=pt,
                    target=target.name,
                    uid=target.uid,
                    role=role,
                    duke_alive=bool(dd and dd.alive),
                    revives_left=revives_left,
                    balloons_left=self.balloons,
                )
            )
        elif state.gw and state.gw.alive and self.ovens:
            self.next_oven = now + 250
            # Use only surviving defenses, keep hidden Teslas and hero patrol margins.
            live = replace(
                self.base,
                defenses=tuple(b for b in state.defenses if b.hp > 0 or b.hidden),
                visible_buildings=tuple(b for b in self.base.visible_buildings if hp.get(b.uid, 1) > 0),
                furnace_tiles=None,
                hidden_hazards=(),  # The dynamic defense set above already includes hidden hazards.
            )
            gw = (state.gw.tile_x, state.gw.tile_y)
            # The live frame already excludes destroyed structures. Do not assume the
            # intended blast succeeded if the Warden is still walking.
            _, spots = _warden_support(live, gw, (-100, -100), self.center)
            for pt in spots:
                if self.screen_zone and now < self.screen_zone[0] and math.dist(pt,self.screen_zone[1])<4.75:
                    continue
                if any(math.dist(pt, prev) < 2 for prev in self.oven_spots):
                    continue
                if self.aq_anchor_xy is not None and self.t_aq_tick > 0 and now < self.t_aq_tick:
                    if math.dist(pt, self.aq_anchor_xy) < 6.0:
                        continue
                if any(math.dist((x, y), pt) < 10 for did, x, y, _ in enemies if 28000000 <= did < 29000000):
                    continue
                self.oven_spots.append(pt)
                emit(FURNACE_ID, pt)
                self.ovens -= 1
                self.next_oven = now + 375
                events.append(dict(event="safe_furnace", tick=now, xy=pt, gw=gw))
                break
        else:
            self.next_oven = now + 125
