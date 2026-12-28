"""Generate a pure-Python zero-dependency SVG visualization of a static MacroPlan.

Uses the exact same layout and plan as ``examples.quickstart`` so any reader can
immediately inspect how the planner solves Fireball + Invisibility geometry,
Flame Flinger standoff, 3-EQ + Dragon Duke + Giant Arrow snipe rays, and main push.

Run from repository root:
    python -m examples.visualize_plan
"""
from __future__ import annotations

import html
import math
from pathlib import Path

from src.planning.macro_plan import HIGH_THREAT_BASE_IDS, analyze_base, compile_macro_plan
from src.planning.macro_search import generate_initial_macro_plans
from src.sim.base_loader import load_th19_layout_as_legend1_doc
from src.sim.fireball_solver import FIREBALL_RADIUS, INVIS_RADIUS, load_building_specs

ROOT = Path(__file__).resolve().parents[1]
TOWN_HALL_ID = 1000001
WALL_ID = 1000010


def _ray_to_border(p0: tuple[float, float], p1: tuple[float, float]) -> tuple[float, float]:
    x0, y0 = p0
    dx, dy = p1[0] - x0, p1[1] - y0
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return p1
    ux, uy = dx / norm, dy / norm
    best_t = 60.0
    for lim in (0.0, 50.0):
        if abs(ux) > 1e-6:
            t = (lim - x0) / ux
            if t > 0.5:
                y = y0 + uy * t
                if -0.5 <= y <= 50.5:
                    best_t = min(best_t, t)
        if abs(uy) > 1e-6:
            t = (lim - y0) / uy
            if t > 0.5:
                x = x0 + ux * t
                if -0.5 <= x <= 50.5:
                    best_t = min(best_t, t)
    return (max(0.0, min(50.0, x0 + ux * best_t)), max(0.0, min(50.0, y0 + uy * best_t)))


def render_plan_svg(
    layout_path: Path,
    out_path: Path,
    *,
    plan_index: int = 0,
    support_policy: str = "gm_v3",
) -> Path:
    doc = load_th19_layout_as_legend1_doc(layout_path)
    base = analyze_base(doc["level"])
    plans = generate_initial_macro_plans(doc, base_analysis=base, max_candidates=16, support_policy=support_policy)
    plan = plans[plan_index]
    compiled = compile_macro_plan(plan, doc, base_analysis=base)
    specs = load_building_specs()

    # Canvas geometry (50x50 map at 14 px/tile = 700x700 + side legend panel)
    scale = 14.0
    pad = 24.0
    map_px = 50.0 * scale
    legend_w = 310.0
    width = int(pad * 2 + map_px + legend_w)
    height = int(pad * 2 + map_px + 28)

    def sx(tx: float) -> float:
        return pad + tx * scale

    def sy(ty: float) -> float:
        return pad + 24.0 + ty * scale

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<defs>",
        '  <marker id="arr-yellow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L7,3 L0,6 Z" fill="#facc15"/></marker>',
        '  <marker id="arr-blue" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L7,3 L0,6 Z" fill="#38bdf8"/></marker>',
        '  <marker id="arr-cyan" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L7,3 L0,6 Z" fill="#818cf8"/></marker>',
        '  <marker id="arr-green" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L7,3 L0,6 Z" fill="#4ade80"/></marker>',
        "</defs>",
        f'<rect width="{width}" height="{height}" fill="#0f172a" rx="10"/>',
        f'<text x="{pad}" y="28" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="700">'
        f'CoC-FBSM-AI Static Tactical Plan Blueprint — {html.escape(layout_path.stem)} ({html.escape(plan.tag)})</text>',
        f'<rect x="{sx(0)}" y="{sy(0)}" width="{map_px}" height="{map_px}" fill="#111827" stroke="#334155" stroke-width="1.5"/>',
    ]

    # Subtle 5-tile grid
    for g in range(5, 50, 5):
        parts.append(f'<line x1="{sx(g)}" y1="{sy(0)}" x2="{sx(g)}" y2="{sy(50)}" stroke="#1e293b" stroke-width="0.8"/>')
        parts.append(f'<line x1="{sx(0)}" y1="{sy(g)}" x2="{sx(50)}" y2="{sy(g)}" stroke="#1e293b" stroke-width="0.8"/>')

    # Non-deployable red-zone shading (run-length merged per row for compact SVG)
    for iy in range(50):
        ix = 0
        while ix < 50:
            if not base.deployable[iy][ix]:
                start = ix
                while ix < 50 and not base.deployable[iy][ix]:
                    ix += 1
                parts.append(
                    f'<rect x="{sx(start):.1f}" y="{sy(iy):.1f}" width="{(ix - start) * scale:.1f}" '
                    f'height="{scale:.1f}" fill="#7f1d1d" fill-opacity="0.16"/>'
                )
            else:
                ix += 1

    # Buildings (walls first, then trash, normal defenses, high-threat defenses, Town Hall)
    walls, trash, defs_norm, defs_high, th_list = [], [], [], [], []
    for b in doc["level"].get("buildings") or []:
        did = int(b["data"])
        sp = specs.get(did)
        w = sp.width if sp else 3
        h = sp.height if sp else 3
        bx, by = float(b["x"]), float(b["y"])
        if did == WALL_ID:
            walls.append((bx, by, w, h))
        elif did == TOWN_HALL_ID:
            th_list.append((bx, by, w, h))
        elif did in HIGH_THREAT_BASE_IDS:
            defs_high.append((bx, by, w, h, sp.name if sp else str(did)))
        elif sp and sp.is_defense:
            defs_norm.append((bx, by, w, h))
        else:
            trash.append((bx, by, w, h))

    for bx, by, w, h in walls:
        parts.append(f'<rect x="{sx(bx)+1:.1f}" y="{sy(by)+1:.1f}" width="{w*scale-2:.1f}" height="{h*scale-2:.1f}" fill="#475569" fill-opacity="0.7"/>')
    for bx, by, w, h in trash:
        parts.append(f'<rect x="{sx(bx)+1:.1f}" y="{sy(by)+1:.1f}" width="{w*scale-2:.1f}" height="{h*scale-2:.1f}" fill="#1e293b" stroke="#334155" stroke-width="0.8"/>')
    for bx, by, w, h in defs_norm:
        parts.append(f'<rect x="{sx(bx)+1:.1f}" y="{sy(by)+1:.1f}" width="{w*scale-2:.1f}" height="{h*scale-2:.1f}" fill="#334155" stroke="#64748b" stroke-width="1"/>')
    for bx, by, w, h, _name in defs_high:
        parts.append(f'<rect x="{sx(bx)+1:.1f}" y="{sy(by)+1:.1f}" width="{w*scale-2:.1f}" height="{h*scale-2:.1f}" fill="#991b1b" fill-opacity="0.85" stroke="#f87171" stroke-width="1.3"/>')
    for bx, by, w, h in th_list:
        parts.append(f'<rect x="{sx(bx)+1:.1f}" y="{sy(by)+1:.1f}" width="{w*scale-2:.1f}" height="{h*scale-2:.1f}" fill="#b45309" stroke="#fbbf24" stroke-width="2"/>')
        parts.append(f'<text x="{sx(bx+w*0.5):.1f}" y="{sy(by+h*0.5)+4:.1f}" text-anchor="middle" fill="#fef3c7" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="700">TH19</text>')

    # Extract compiled Invisibility & EQ casts
    invis_pts = []
    for e in compiled["cmd"]:
        if int(e["ct"]) == 7495 and int(e["c"]["d"]) == 26000035:
            invis_pts.append((float(e["c"]["x"]) / 512.0, float(e["c"]["y"]) / 512.0))

    # 1. Fireball target & 6.0-tile splash radius
    fbx, fby = plan.fb_target_xy
    parts.append(
        f'<circle cx="{sx(fbx):.1f}" cy="{sy(fby):.1f}" r="{FIREBALL_RADIUS*scale:.1f}" '
        f'fill="#ef4444" fill-opacity="0.16" stroke="#ef4444" stroke-width="2" stroke-dasharray="6,4"/>'
    )
    parts.append(f'<circle cx="{sx(fbx):.1f}" cy="{sy(fby):.1f}" r="5" fill="#ef4444" stroke="#ffffff" stroke-width="1.5"/>')

    # 2. Invisibility 4.0-tile circles
    for ix, iy in invis_pts:
        parts.append(
            f'<circle cx="{sx(ix):.1f}" cy="{sy(iy):.1f}" r="{INVIS_RADIUS*scale:.1f}" '
            f'fill="#c084fc" fill-opacity="0.20" stroke="#c084fc" stroke-width="1.8"/>'
        )
        parts.append(f'<circle cx="{sx(ix):.1f}" cy="{sy(iy):.1f}" r="3.2" fill="#e9d5ff"/>')

    # 3. Grand Warden entry -> walk toward Fireball + Recall safe corner
    gwx, gwy = plan.gw_entry_xy
    rcx, rcy = plan.recall_redeploy_xy
    parts.append(
        f'<line x1="{sx(gwx):.1f}" y1="{sy(gwy):.1f}" x2="{sx(fbx):.1f}" y2="{sy(fby):.1f}" '
        f'stroke="#facc15" stroke-width="2.2" stroke-dasharray="5,3" marker-end="url(#arr-yellow)"/>'
    )
    parts.append(f'<circle cx="{sx(gwx):.1f}" cy="{sy(gwy):.1f}" r="6" fill="#facc15" stroke="#111827" stroke-width="1.5"/>')
    parts.append(f'<text x="{sx(gwx)-14:.1f}" y="{sy(gwy)-9:.1f}" fill="#fef08a" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="700">GW</text>')
    parts.append(f'<circle cx="{sx(rcx):.1f}" cy="{sy(rcy):.1f}" r="5.5" fill="none" stroke="#facc15" stroke-width="2" stroke-dasharray="3,2"/>')
    parts.append(f'<text x="{sx(rcx)+8:.1f}" y="{sy(rcy)-4:.1f}" fill="#fde047" font-family="Segoe UI, Arial, sans-serif" font-size="10" font-weight="600">GW Recall</text>')

    # 4. Flame Flinger corner & 10.5-tile standoff arc
    ffx, ffy = plan.ff_xy
    parts.append(
        f'<circle cx="{sx(ffx):.1f}" cy="{sy(ffy):.1f}" r="{10.5*scale:.1f}" '
        f'fill="#fb923c" fill-opacity="0.10" stroke="#fb923c" stroke-width="1.8" stroke-dasharray="5,4"/>'
    )
    parts.append(f'<circle cx="{sx(ffx):.1f}" cy="{sy(ffy):.1f}" r="6" fill="#fb923c" stroke="#111827" stroke-width="1.5"/>')
    parts.append(f'<text x="{sx(ffx)+9:.1f}" y="{sy(ffy)+13:.1f}" fill="#fed7aa" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="700">FF (10.5t)</text>')

    # 5. 3-EQ core + Dragon Duke center-crossing dash + Archer Queen Giant Arrow ray
    eqx, eqy = plan.core_eq_xy
    parts.append(
        f'<circle cx="{sx(eqx):.1f}" cy="{sy(eqy):.1f}" r="{4.7*scale:.1f}" '
        f'fill="#38bdf8" fill-opacity="0.14" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="4,3"/>'
    )
    ddx, ddy = plan.dd_xy
    dd_end = _ray_to_border((ddx, ddy), (25.0, 25.0))
    parts.append(
        f'<line x1="{sx(ddx):.1f}" y1="{sy(ddy):.1f}" x2="{sx(dd_end[0]):.1f}" y2="{sy(dd_end[1]):.1f}" '
        f'stroke="#38bdf8" stroke-width="2.2" marker-end="url(#arr-blue)"/>'
    )
    parts.append(f'<circle cx="{sx(ddx):.1f}" cy="{sy(ddy):.1f}" r="5.5" fill="#38bdf8" stroke="#111827" stroke-width="1.5"/>')
    parts.append(f'<text x="{sx(ddx)+8:.1f}" y="{sy(ddy)+4:.1f}" fill="#bae6fd" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="700">DD Dash</text>')

    aqx, aqy = plan.aq_xy
    pm = compiled.get("_phase_meta") or {}
    anc = pm.get("aq_anchor_xy") or [eqx, eqy]
    aq_end = _ray_to_border((aqx, aqy), (float(anc[0]), float(anc[1])))
    parts.append(
        f'<line x1="{sx(aqx):.1f}" y1="{sy(aqy):.1f}" x2="{sx(aq_end[0]):.1f}" y2="{sy(aq_end[1]):.1f}" '
        f'stroke="#818cf8" stroke-width="2.2" stroke-dasharray="7,3" marker-end="url(#arr-cyan)"/>'
    )
    parts.append(f'<circle cx="{sx(aqx):.1f}" cy="{sy(aqy):.1f}" r="5.5" fill="#818cf8" stroke="#111827" stroke-width="1.5"/>')
    parts.append(f'<text x="{sx(aqx)-14:.1f}" y="{sy(aqy)+16:.1f}" fill="#c7d2fe" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="700">AQ Arrow</text>')

    # 6. Main push vector
    pc = pm.get("push_center_xy") or [25.0, 2.0]
    px0, py0 = float(pc[0]), float(pc[1])
    px1 = px0 + (25.0 - px0) * 0.45
    py1 = py0 + (25.0 - py0) * 0.45
    parts.append(
        f'<line x1="{sx(px0):.1f}" y1="{sy(py0):.1f}" x2="{sx(px1):.1f}" y2="{sy(py1):.1f}" '
        f'stroke="#4ade80" stroke-width="3.2" marker-end="url(#arr-green)"/>'
    )
    parts.append(f'<circle cx="{sx(px0):.1f}" cy="{sy(py0):.1f}" r="5.5" fill="#4ade80" stroke="#111827" stroke-width="1.5"/>')
    parts.append(f'<text x="{sx(px0)-28:.1f}" y="{sy(py0)-7:.1f}" fill="#bbf7d0" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="700">Main Push</text>')

    # Right-side Legend Panel
    lx = pad + map_px + 20.0
    ly = sy(0)
    parts.append(f'<rect x="{lx}" y="{ly}" width="{legend_w - 24}" height="{map_px}" fill="#1e293b" rx="8" stroke="#334155"/>')
    parts.append(f'<text x="{lx+16}" y="{ly+28}" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="14" font-weight="700">Planner Geometry Output</text>')
    parts.append(f'<text x="{lx+16}" y="{ly+48}" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="11">Generated directly by examples.visualize_plan</text>')

    legend_items = [
        ("#ef4444", "Fireball Target + 6.0t Splash", f"({fbx:.1f}, {fby:.1f}) + {plan.fb_eq_count} EQ"),
        ("#c084fc", "Invisibility Circles (R=4.0t)", f"{len(invis_pts)} spells blocking front defenses"),
        ("#facc15", "Grand Warden Entry & Recall", f"Entry ({gwx:.1f},{gwy:.1f}) -> Recall ({rcx:.1f},{rcy:.1f})"),
        ("#fb923c", "Flame Flinger (10.5t Standoff)", f"Corner ({ffx:.1f}, {ffy:.1f})"),
        ("#38bdf8", "3-EQ Core & Dragon Duke Dash", f"Core ({eqx:.1f},{eqy:.1f}), ray via (25,25)"),
        ("#818cf8", "Archer Queen Giant Arrow", f"AQ ({aqx:.1f},{aqy:.1f}) via anchor ({float(anc[0]):.1f},{float(anc[1]):.1f})"),
        ("#4ade80", "Main Push Entry Vector", f"Edge {plan.push_edge} at ({px0:.1f}, {py0:.1f})"),
        ("#991b1b", "High-Threat Defenses", "Monolith / CC / Revenge / Rage / Spitter"),
        ("#b45309", "Town Hall 19 + Red Zone", "Shaded tiles = non-deployable interior"),
    ]
    cy = ly + 82
    for col, title, sub in legend_items:
        parts.append(f'<circle cx="{lx+24}" cy="{cy-4}" r="6" fill="{col}"/>')
        parts.append(f'<text x="{lx+38}" y="{cy}" fill="#f1f5f9" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="600">{html.escape(title)}</text>')
        parts.append(f'<text x="{lx+38}" y="{cy+16}" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="10.5">{html.escape(sub)}</text>')
        cy += 48

    parts.append(f'<line x1="{lx+16}" y1="{ly+map_px-96}" x2="{lx+legend_w-40}" y2="{ly+map_px-96}" stroke="#334155"/>')
    parts.append(f'<text x="{lx+16}" y="{ly+map_px-72}" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="11.5" font-weight="600">Plan Stats (Static, Unscored)</text>')
    parts.append(f'<text x="{lx+16}" y="{ly+map_px-52}" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="11">Fireball candidates found: {len(base.fb_candidates)}</text>')
    parts.append(f'<text x="{lx+16}" y="{ly+map_px-34}" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="11">Initial MacroPlans generated: {len(plans)}</text>')
    parts.append(f'<text x="{lx+16}" y="{ly+map_px-16}" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="11">Compiled commands (plan #0): {len(compiled["cmd"])}</text>')
    parts.append("</svg>\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def main() -> None:
    layout = ROOT / "layouts/th19-batch1/th19-atrasis-08.json"
    out = ROOT / "docs/media/tactical_plan_demo.svg"
    render_plan_svg(layout, out)
    print(f"Rendered static tactical plan SVG -> {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
