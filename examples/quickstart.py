"""Minimal pure-Python offline static planning demo (no native engine required).

Run from repository root:
    python -m examples.quickstart
"""
from __future__ import annotations

from pathlib import Path
import sys

from src.planning.macro_plan import analyze_base, compile_macro_plan
from src.planning.macro_search import generate_initial_macro_plans
from src.sim.base_loader import load_th19_layout_as_legend1_doc

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    layout_path = ROOT / "layouts/th19-batch1/th19-atrasis-08.json"
    doc = load_th19_layout_as_legend1_doc(layout_path)
    base = analyze_base(doc["level"])
    plans = generate_initial_macro_plans(doc, base_analysis=base, max_candidates=16)
    compiled = compile_macro_plan(plans[0], doc, base_analysis=base)

    print(
        f"找到 {len(base.fb_candidates)} 个火球落点，生成 {len(plans)} 套候选方案，"
        f"首套含 {len(compiled['cmd'])} 条指令（静态生成，尚未经过仿真评分）"
    )


if __name__ == "__main__":
    main()
