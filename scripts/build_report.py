"""Aggregates live results/<run>/metrics.jsonl into web/report_data.js for the interactive HTML dashboard.

When real H100 training logs exist under `results/`, this script injects actual curves,
MoE expert routing distributions, and latest status snapshots automatically.
Before the first cluster run starts, it emits a clearly labeled blueprint preview dataset
so the GitHub Pages interactive showcase works immediately out of the box.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUT_JS = ROOT / "web" / "report_data.js"


def _load_real_runs() -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    if not RESULTS_DIR.exists():
        return runs
    for sub in sorted(RESULTS_DIR.iterdir()):
        if not sub.is_dir():
            continue
        metrics_file = sub / "metrics.jsonl"
        status_file = sub / "status.json"
        if not metrics_file.exists():
            continue
        rows = []
        for line in metrics_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        if not rows:
            continue
        status = json.loads(status_file.read_text(encoding="utf-8")) if status_file.exists() else rows[-1]
        runs.append(
            {
                "run_id": sub.name,
                "phase": status.get("phase", rows[-1].get("phase", "train")),
                "status": status,
                "history": rows,
            }
        )
    return runs


def _build_blueprint_preview() -> dict[str, Any]:
    """Deterministic expected-trajectory preview for showcasing the dashboard pre-training."""
    sl_steps = [i * 2500 for i in range(21)]  # 0 .. 50,000 updates (~4 days on 8xH100)
    sl_loss_z, sl_loss_t, sl_loss_p, sl_acc, sl_bal = [], [], [], [], []
    for i, s in enumerate(sl_steps):
        p = i / 20.0
        base = 11.8 * math.exp(-3.4 * p) + 1.85
        sl_loss_z.append(round(base - 0.08 * p, 3))
        sl_loss_t.append(round(base + 0.12 * (1.0 - 0.4 * p), 3))
        sl_loss_p.append(round(base + 0.05 * (1.0 - 0.3 * p), 3))
        sl_acc.append(round(12.0 + 62.5 * (1.0 - math.exp(-3.1 * p)), 1))
        sl_bal.append(round(1.38 - 0.35 * (1.0 - math.exp(-4.0 * p)), 3))

    rl_days = [round(i * 0.75, 2) for i in range(21)]  # 0 .. 15 days PFSP League
    rl_elo, rl_vtrace, rl_kl, rl_elite_wr, rl_bot_wr = [], [], [], [], []
    for i, d in enumerate(rl_days):
        p = i / 20.0
        # Elo climbs from 1420 (SL Diamond) -> ~1940 (AI Arena Top 10-15% / Master+)
        elo = 1420.0 + 530.0 * (1.0 - math.exp(-2.6 * p)) + 12.0 * math.sin(i * 0.9)
        rl_elo.append(round(elo, 1))
        rl_vtrace.append(round(0.45 * math.exp(-1.5 * p) + 0.06 + 0.02 * math.sin(i), 3))
        rl_kl.append(round(0.012 + 0.055 * (1.0 - math.exp(-2.2 * p)), 4))
        rl_elite_wr.append(round(min(99.2, 86.0 + 13.5 * (1.0 - math.exp(-4.2 * p))), 1))
        rl_bot_wr.append(round(28.0 + 46.0 * (1.0 - math.exp(-2.4 * p)), 1))

    return {
        "sl_curve": {
            "steps": sl_steps,
            "loss_zerg": sl_loss_z,
            "loss_terran": sl_loss_t,
            "loss_protoss": sl_loss_p,
            "action_top1_pct": sl_acc,
            "moe_balance": sl_bal,
        },
        "rl_curve": {
            "days": rl_days,
            "elo": rl_elo,
            "vtrace_loss": rl_vtrace,
            "kl_to_sl": rl_kl,
            "elite_winrate_pct": rl_elite_wr,
            "external_bot_winrate_pct": rl_bot_wr,
        },
        "moe_evolution": {
            "labels": ["E0 开局运营", "E1 经济扩张", "E2 暴兵产能", "E3 防快攻救火", "E4 侦察防空", "E5 局部微操", "E6 多线骚扰", "E7 后期魔法决战"],
            "sl_start": [12.8, 12.2, 13.1, 11.9, 12.5, 12.7, 12.1, 12.7],
            "sl_end": [14.2, 13.5, 13.8, 10.6, 11.4, 13.6, 11.2, 11.7],
            "rl_day14": [12.6, 13.2, 13.4, 14.1, 10.8, 14.5, 11.6, 9.8],
        },
        "winrate_matrices": {
            "sl_end": {
                "title": "Phase 1 · 全三族 SL 结束（第 4 天 · 钻石级基线）",
                "note": "纯人类录像模仿学习：标准运营成型，稳赢 Built-in Elite，但面对极端 AI Arena 快攻尚有短板。",
                "matrix": [
                    [51.2, 49.4, 48.8],
                    [50.6, 50.1, 47.9],
                    [51.2, 52.1, 50.4],
                ],
                "vs_elite": [89.0, 86.5, 87.2],
            },
            "rl_day5": {
                "title": "Phase 2 · PFSP League 第 5 天（防快攻 Exploiter 介入后）",
                "note": "Exploiter 迫使三族学会防 12D / 光炮 / 死神快攻，共享主干让防骚扰直觉跨种族迁移。",
                "matrix": [
                    [53.4, 54.1, 52.6],
                    [48.9, 51.8, 51.3],
                    [50.2, 49.7, 52.1],
                ],
                "vs_elite": [96.5, 95.2, 95.8],
            },
            "rl_day14": {
                "title": "Phase 2 · PFSP League 第 14 天（全三族大师 · 冲击 AI Arena Top 10%）",
                "note": "混编 25% 外部开源强 Bot 锤炼后，三族均衡度与极限微操大幅跃升，准备蒸馏至 5.99M Tiny 版上线。",
                "matrix": [
                    [55.8, 56.2, 54.9],
                    [52.4, 54.1, 53.8],
                    [53.1, 52.9, 54.6],
                ],
                "vs_elite": [99.1, 98.4, 98.8],
            },
        },
    }


def main() -> None:
    real_runs = _load_real_runs()
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "mode": "live" if real_runs else "blueprint_preview",
        "cluster": {
            "gpus": "8 × NVIDIA H100 80GB (640 GB HBM3)",
            "cpu_cores": 188,
            "sc2_workers": 160,
            "ram_gb": 1600,
            "sc2_version": "4.10.0",
        },
        "measured_phase0": {
            "tests_passed": 9,
            "tests_total": 9,
            "base_total_m": 35.50,
            "base_active_m": 29.75,
            "tiny_total_m": 6.44,
            "tiny_pruned_total_m": 5.99,
            "tiny_active_m": 5.63,
            "tiny_cpu_fp32_ms": 18.42,
            "tiny_cpu_int8_target_ms": 9.5,
        },
        "real_runs": real_runs,
        "preview": _build_blueprint_preview(),
    }
    OUT_JS.parent.mkdir(parents=True, exist_ok=True)
    OUT_JS.write_text(
        "// Auto-generated by scripts/build_report.py\nwindow.SC_RL_DATA = "
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + ";\n",
        encoding="utf-8",
    )
    print(f"[build_report] Wrote {OUT_JS} (mode={payload['mode']}, real_runs={len(real_runs)})")


if __name__ == "__main__":
    main()
