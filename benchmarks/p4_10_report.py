"""Portable, resumable progress and paired statistics for the overnight study."""
from __future__ import annotations
import csv
import io
import json
import os
import time
from datetime import datetime
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (25, 120, 600, 1800)


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_bytes())


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    if not isinstance(data, str):
        data = json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False)
    tmp.write_text(data, encoding="utf-8")
    for attempt in range(6):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.15)


def event(out, kind, **fields):
    with (out / "events.jsonl").open("a", encoding="utf-8") as f:
        print(json.dumps(dict(at=stamp(), event=kind, **fields), ensure_ascii=False), file=f)


def row(case, folder, snap, v):
    win = snap.get("winner") or {}
    counts = snap["counters"]
    return dict(case_id=case["case_id"], cohort=case["cohort"], family=case["d4_family"],
                budget_s=snap["budget_s"], status=snap["selection_status"],
                reason=snap["stop_reason"], last_complete_s=round(snap["last_completed_s"], 4),
                rounds=counts.get("rounds", 0), unique_screened=counts.get("screen", 0),
                R2=counts.get("r2", 0), sims=counts.get("sims", 0),
                invalid=counts.get("invalid_sims", 0), plan_sha=win.get("provenance", {}).get("plan_sha"),
                heldout=v["status"], usable=v.get("primary_eligible", False),
                exact_match=v.get("exact_reproduced"), exact_stars=v.get("exact", {}).get("stars"),
                exact_destruction=v.get("exact", {}).get("destruction"),
                n=v.get("n", 0), valid=v.get("valid_runs", 0), triples=v.get("three_stars"),
                mean_pct=v.get("mean_dest_pct"), le1=v.get("p_le1"), folder=folder)


def summarize(out, completed, total, state):
    rows = [r for entry in completed.values() for r in entry["rows"]]
    lines = ["# P4.10.2 离线评测", "", f"更新于 {stamp()}　{state}",
             f"已处理 {len(completed)} / {total} 阵，共 {len(rows)} 个预算快照。",
             "只统计有有效复筛、Exact 复现一致且独立复评有效的快照。三星率按全部复评次数计算，平均摧毁率按各阵有效样本均值计算。",
             "未完成、降级或异常的样本另见明细。本次为开发阵仿真，不能外推为陌生阵实机胜率。", "",
             "| 组别 | 秒 | 可用 / 已处理 | 三星 / 复评 | 三星率 | 平均摧毁率 | 每阵平均初筛数 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    by = {}
    for cohort, label in [("all", "合计"), ("diagnostic", "诊断"), ("extension", "扩展")]:
        for budget in sorted({r["budget_s"] for r in rows}):
            subset = [r for r in rows if r["budget_s"] == budget and cohort in ("all", r["cohort"])]
            valid = [r for r in subset if r["usable"]]
            if cohort == "all":
                by[budget] = {r["case_id"]: r for r in valid}
            if not subset:
                continue
            n = sum(r["n"] for r in valid)
            t = sum(r["triples"] for r in valid)
            stats = (f"{t}/{n} | {t/n:.2%} | {mean(r['mean_pct'] for r in valid):.2f}%"
                     if valid else "— | — | —")
            lines.append(f"| {label} | {budget} | {len(valid)}/{len(subset)} | {stats} | "
                         f"{mean(r['unique_screened'] for r in subset):.1f} |")
    lines += ["", "## 与同阵 25 秒快照配对的差异", "",
              "| 秒 | 配对阵数 | 三星率变化（百分点） | 摧毁率变化（百分点） | 初筛数增加的阵数 |",
              "| ---: | ---: | ---: | ---: | ---: |"]
    for budget, group in by.items():
        if budget == 25:
            continue
        pairs = [(by[25][k], v) for k, v in group.items() if k in by.get(25, {})]
        if not pairs:
            continue
        d3 = mean(b["triples"]/b["n"] - a["triples"]/a["n"] for a, b in pairs)
        dd = mean(b["mean_pct"] - a["mean_pct"] for a, b in pairs)
        more = sum(b["unique_screened"] > a["unique_screened"] for a, b in pairs)
        lines.append(f"| {budget} | {len(pairs)} | {100*d3:+.2f} | {dd:+.2f} | {more} |")
    controls = []
    for path in sorted((out / "controls").glob("*.json")):
        data = read(path)
        verify = data.get("independent_control", {})
        controls.append((path.stem, data, verify))
    if controls:
        matches = [(by[25][key], hv) for key, data, hv in controls
                   if key in by.get(25, {}) and data.get("delivered_in_25s")
                   and data.get("winner_source") == "stage2_crn" and hv.get("status") == "evaluated"]
        on_time = sum(r.get("delivered_in_25s", False) and r.get("ok", False) for _, r, _ in controls)
        lines += ["", "## 余时追加的生产搜索器对照", "",
                  f"已处理 {len(controls)} 阵，{on_time} 阵在 25 秒内返回方案，"
                  f"其中可配对 {len(matches)} 阵。耗时不含独立复评和实机导出。"]
        if matches:
            change = mean(a["triples"]/a["n"] - b["three_stars"]/b["n"] for a, b in matches)
            lines.append(f"持续搜索 25 秒快照相对按时返回的生产对照，配对三星率变化 {100*change:+.2f} 个百分点。")
    lines += ["", "每份优胜方案按固定的 16 个独立种子复评。相同阵型的多次扰动相关。"
              "长预算组含刻意选取的诊断阵，解读时应分组。", "",
              "[逐阵明细](scores.csv) · [任务事件](events.jsonl) · [冻结清单](plan.json)"]
    if rows:
        buf = io.StringIO(newline="")
        w = csv.DictWriter(buf, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        atomic(out / "scores.csv", "\ufeff" + buf.getvalue())
    atomic(out / "summary.md", "\n".join(lines) + "\n")
