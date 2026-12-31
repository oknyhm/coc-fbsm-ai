"""Private wizard observations between two consecutive main-controller ticks."""
from __future__ import annotations

from src.sim.battle_state import UnitSnapshot
from src.sim.noise_model import ExecutionNoiseInjector
from src.skills.wizard_cleanup import WIZARD_UNIT_ID, classify_and_pick_wizard_cleanup


def gate_open(gate, elapsed, destroyed):
    if gate == "open":
        return True
    if gate == "hall_or_110":
        return destroyed or elapsed >= 110
    if gate == "hall":
        return destroyed
    raise ValueError(f"Unknown wizard gate {gate!r}")


class WizardSteps:
    """Observe and cast without advancing the main controller's next observation.

    Never expose private frames to main skills. A shadow run takes the same
    observations and consumes its own RNG but suppresses the wizard taps.
    """

    def __init__(self, count, cfg, profile, seed, buildings):
        self.left = count
        self.cfg = cfg
        self.noise = ExecutionNoiseInjector(profile, seed=int(seed) ^ 0x57495A) if profile else None
        self.walls = [(int(b.get("id", 500000000+i)), (b["x"]+.5,b["y"]+.5))
                      for i,b in enumerate(buildings) if b["data"] == 1000010]
        self.hall = next((int(b.get("id", 500000000+i)) for i,b in enumerate(buildings)
                          if b["data"] == 1000001), None)
        self.due = 0
        self.pending = None
        self.targets = []
        self.events = []
        self.calls = 0

    def observe(self, result, tick, first, base, defenses, revealed):
        hp = {int(b["id"]): int(b["hp"]) for b in result["frame"]["buildings"]}
        dead = (hp.get(self.hall,1) <= 0 or result.get("stars",0) >= 2 or
                (result.get("stars")==1 and result["destruction"]<50))
        self.due = tick + 64
        if not gate_open(self.cfg.wizard_gate, (tick-first)/62.5, dead):
            return
        heroes, enemies = {}, []
        sides = {a[0]:a for a in result["actorVisualFrame"][1]}
        for a in result["actorFrame"][1]:
            side = sides.get(a[0])
            if not side or a[4] <= 0:
                continue
            did, x, y = a[1], a[2]/512, a[3]/512
            if side[1] == 1:
                enemies.append((did,x,y,0))
            elif side[1] == 0 and 28000000 <= did < 29000000:
                heroes[did] = UnitSnapshot(did,x,y,a[4]/max(1,a[5]),True)
        precise = self.cfg.wizard_precise
        latency = self.cfg.latency.total_reaction_ticks
        decision = classify_and_pick_wizard_cleanup(
            now_tick=tick, first_dep_tick=first, wizards_left=self.left,
            base=base, live_all_bldg_hp=hp, alive_defenses=defenses(result["frame"],revealed),
            alive_walls=[xy for uid,xy in self.walls if hp.get(uid,1)>0],
            live_heroes=heroes, live_enemies=enemies, prior_wizard_targets=self.targets,
            precise=precise, reaction_s=latency/62.5, safe_grid=self.cfg.wizard_safe_grid,
        )
        if decision is None:
            return
        delay = latency + (self.noise.sample_tick_offset() if self.noise else 0)
        self.due = tick + max(1,delay)
        self.pending = (decision, tick, dead)

    def advance(self, sess, now, end, batch, flags, first, base, defenses, revealed):
        # Native LIVE accepts commands only at the current tick. Split the
        # interval internally, then return *only* its original end observation.
        self.due = max(now+1, self.due, first+5125)
        submitted = []
        cursor, commands = now, batch
        main_receipt = None
        wizard = None
        while True:
            private = self.left and self.due < end and self.due < first+11250
            target = self.due if private else end
            sample = private and self.pending is None
            fields = dict(buildings=True, actors=True, actor_visuals=True,
                          spells=flags["spells"]) if sample else flags
            r = sess.live_step(target,commands,**fields)
            self.calls += 1
            if cursor == now:
                main_receipt = r.get("commandApplied")
            if wizard is not None:
                submitted.append((cursor, wizard, r.get("commandApplied"), self.events[-1]))
                wizard = None
            if (not private or r.get("ended") or r.get("contextFinished") or
                    r.get("status") or r.get("destruction",0)>=100 or r.get("finalTick",target)<target):
                r["commandApplied"] = main_receipt
                return r, submitted
            cursor, commands = target, []
            if sample:
                self.observe(r,cursor,first,base,defenses,revealed)
                continue
            d, observed, hall = self.pending
            self.pending = None
            x,y = d.drop_xy
            cmd = dict(ct=7962,c=dict(base=dict(t=cursor),d=WIZARD_UNIT_ID,x=round(x*512),y=round(y*512)))
            noise = self.noise.perturb_xy_in_place(cmd,cursor) if self.noise else {}
            xy = (cmd["c"]["x"]/512,cmd["c"]["y"]/512)
            if not self.cfg.wizard_precise:
                b = next(b for b in base.visible_buildings if b.uid==d.target_uid)
                xy = (b.cx,b.cy)
            self.targets.append((d.target_uid,xy))
            self.events.append(dict(tick=cursor, observed=observed, event=d.reason,
                                    uid=d.target_uid, target=d.target_name, hp=d.target_hp,
                                    hall=hall, xy=d.drop_xy, clear=d.wiz_clear_s,
                                    noise=noise, shadow=self.cfg.wizard_shadow))
            if not self.cfg.wizard_shadow:
                wizard = cmd
                commands = [cmd]
            self.left -= 1
            self.due = cursor + 96
