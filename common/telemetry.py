"""Structured GPU training telemetry, experiment registry, and Lark (Feishu) notification bridge.

Persistent layout under `results/` (stored directly on ByteNAS / workspace disk):
  results/
  ├── runs_index.json              # Global index of all training runs (phase / mode / strategy / status)
  ├── league_graph.json            # Auto-exported PFSP League graph (Phase 2)
  └── <run_id>/
      ├── run_meta.json            # Immutable metadata: phase, mode, strategy, git commit, hw, hyperparams, dataset
      ├── metrics.jsonl            # Append-only step telemetry (global + per_race + per_head_nll + policy_stats + moe)
      ├── evals.jsonl              # Periodic policy-effectiveness evaluations (winrate matrix, val metrics, APM)
      ├── events.jsonl             # Lifecycle milestones (start, checkpoint, router_unfreeze, snapshot, alert, done)
      ├── status.json              # Atomic latest snapshot
      └── last_lark_card.json      # Latest Feishu Interactive Card preview
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import shutil
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch


def _sign_feishu_webhook(timestamp: int, secret: str) -> str:
    string_to_sign = f"{timestamp}\n{secret}".encode("utf-8")
    digest = hmac.new(string_to_sign, digestmod=hashlib.sha256).digest()
    return base64.b64encode(digest).decode("utf-8")


def _get_git_commit(repo_root: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def compute_moe_health(usage: list[float]) -> tuple[float, float]:
    """Returns (normalized_entropy in [0, 1], max_expert_load in [0, 1])."""
    if not usage:
        return 0.0, 0.0
    n = len(usage)
    total = sum(max(0.0, float(v)) for v in usage)
    if total <= 0.0 or n <= 1:
        return 0.0, 0.0
    probs = [max(0.0, float(v)) / total for v in usage]
    ent = -sum(p * math.log(p) for p in probs if p > 1e-12)
    norm_ent = ent / math.log(float(n))
    return round(norm_ent, 4), round(max(probs), 4)


def get_gpu_telemetry() -> dict[str, Any]:
    """Collects lightweight GPU memory stats without external dependencies."""
    if not torch.cuda.is_available():
        return {"device": "cpu_or_mps", "gpu_count": 0}
    count = torch.cuda.device_count()
    alloc_gb = torch.cuda.memory_allocated(0) / (1024**3)
    reserved_gb = torch.cuda.memory_reserved(0) / (1024**3)
    max_alloc_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
    return {
        "device": torch.cuda.get_device_name(0),
        "gpu_count": count,
        "mem_alloc_gb": round(alloc_gb, 2),
        "mem_reserved_gb": round(reserved_gb, 2),
        "mem_peak_gb": round(max_alloc_gb, 2),
    }


def build_lark_card(
    run_id: str,
    phase: str,
    status: str,
    metrics: dict[str, Any],
    alert: str | None = None,
) -> dict[str, Any]:
    """Constructs a Feishu Interactive Card with human summary + machine-parseable telemetry."""
    template = "blue"
    icon = "🚀"
    if status == "completed":
        template = "green"
        icon = "✅"
    elif status == "error" or alert:
        template = "red"
        icon = "🚨"

    host = socket.gethostname()
    step = metrics.get("step", 0)
    total_steps = metrics.get("total_steps", 0)
    pct = (100.0 * step / total_steps) if total_steps else 0.0

    lines = [
        f"**Host**: `{host}` | **Phase**: `{phase}` | **Status**: `{status}`",
        f"**Progress**: `{step:,} / {total_steps:,}` ({pct:.1f}%) | **Throughput**: `{metrics.get('steps_per_sec', 0):.1f} steps/s`",
    ]
    if "loss" in metrics:
        pstats = metrics.get("policy_stats") or {}
        ppl = pstats.get("action_type_perplexity")
        ppl_str = f" | **PPL**: `{ppl:.1f}`" if ppl is not None else ""
        val_str = f" | **Val**: `{metrics['val_loss']:.4f}`" if metrics.get("val_loss") is not None else ""
        lines.append(
            f"**Loss**: `{metrics['loss']:.4f}`{val_str} | "
            f"**ActionTop1**: `{metrics.get('acc_action_type', 0) * 100:.1f}%`{ppl_str} | "
            f"**MoE Bal**: `{metrics.get('moe_balance_loss', 0):.3f}`"
        )
    per_race = metrics.get("per_race")
    if isinstance(per_race, dict) and per_race:
        parts = []
        for rk, lbl in (("zerg", "Z"), ("terran", "T"), ("protoss", "P")):
            rv = per_race.get(rk)
            if isinstance(rv, dict) and rv.get("count", 0) > 0:
                if "loss" in rv:
                    parts.append(f"{lbl}:{rv['loss']:.3f}")
                elif "reward_mean" in rv:
                    parts.append(f"{lbl}:r={rv['reward_mean']:+.2f}")
        if parts:
            lines.append(f"**Per-Race**: `{' | '.join(parts)}`")
    if "vtrace_loss" in metrics:
        pstats = metrics.get("policy_stats") or {}
        lg = metrics.get("league") or {}
        sp_wr = pstats.get("selfplay_wr")
        bot_wr = pstats.get("bot_wr")
        sp_s = f"{sp_wr * 100:.1f}%" if sp_wr is not None else "n/a"
        bot_s = f"{bot_wr * 100:.1f}%" if bot_wr is not None else "n/a"
        lines.append(
            f"**RL Loss**: vtrace=`{metrics['vtrace_loss']:.4f}`, upgo=`{metrics.get('upgo_loss', 0):.4f}`, "
            f"kl=`{metrics.get('kl_loss', 0):.4f}`, val=`{metrics.get('value_loss', 0):.4f}` (EV=`{pstats.get('value_explained_var', 0):.2f}`)"
        )
        lines.append(
            f"**Self-Play Arena**: Elo=`{lg.get('main_elo', 1500.0):.1f}` | SP_WR=`{sp_s}` | Bot_WR=`{bot_s}` | "
            f"Games=`{pstats.get('games_done', 0)}` | CmdExec=`{pstats.get('cmd_exec_rate', 0) * 100:.1f}%` | "
            f"Army=`{pstats.get('avg_army', 0):.1f}` | Killed=`{pstats.get('avg_killed', 0):.0f}`"
        )
    if "gpu_mem_peak_gb" in metrics:
        lines.append(f"**GPU Peak VRAM**: `{metrics['gpu_mem_peak_gb']} GB` (x{metrics.get('gpu_count', 1)})")
    if "moe_usage" in metrics and isinstance(metrics["moe_usage"], list):
        usage_str = ", ".join(f"E{i}:{v * 100:.0f}%" for i, v in enumerate(metrics["moe_usage"]))
        pstats = metrics.get("policy_stats") or {}
        h_norm = pstats.get("moe_entropy_norm")
        h_str = f" (H={h_norm:.2f})" if h_norm is not None else ""
        lines.append(f"**MoE Routing{h_str}**: `{usage_str}`")
    if alert:
        lines.append(f"**ALERT**: {alert}")

    # Compact machine-readable line so an AI assistant reading the Lark group can parse exact numbers
    compact_payload = {
        "run_id": run_id,
        "phase": phase,
        "status": status,
        "step": step,
        "total_steps": total_steps,
        "loss": metrics.get("loss"),
        "val_loss": metrics.get("val_loss"),
        "steps_per_sec": metrics.get("steps_per_sec"),
        "acc_action_type": metrics.get("acc_action_type"),
        "moe_balance_loss": metrics.get("moe_balance_loss"),
        "per_race_loss": {
            rk: per_race[rk].get("loss")
            for rk in ("zerg", "terran", "protoss")
            if isinstance(per_race, dict) and isinstance(per_race.get(rk), dict) and "loss" in per_race[rk]
        }
        or None,
        "alert": alert,
    }
    if "vtrace_loss" in metrics:
        pstats = metrics.get("policy_stats") or {}
        lg = metrics.get("league") or {}
        compact_payload.update(
            {
                "main_elo": lg.get("main_elo"),
                "kl_loss": metrics.get("kl_loss"),
                "value_loss": metrics.get("value_loss"),
                "value_ev": pstats.get("value_explained_var"),
                "selfplay_wr": pstats.get("selfplay_wr"),
                "bot_wr": pstats.get("bot_wr"),
                "cmd_exec_rate": pstats.get("cmd_exec_rate"),
                "games_done": pstats.get("games_done"),
            }
        )
    lines.append(f"\n`[SC-RL-TELEMETRY] {json.dumps(compact_payload, ensure_ascii=False)}`")

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": f"{icon} sc-rl | {run_id} ({phase})"},
                "template": template,
            },
            "elements": [
                {"tag": "markdown", "content": "\n".join(lines)},
            ],
        },
    }


class LarkReporter:
    """Non-blocking Lark notifier (Webhook primary, lark-cli fallback)."""

    def __init__(
        self,
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
        chat_id: str | None = None,
        min_interval_sec: float = 300.0,
    ) -> None:
        self.webhook_url = (webhook_url or os.environ.get("LARK_WEBHOOK_URL", "")).strip()
        self.webhook_secret = (webhook_secret or os.environ.get("LARK_WEBHOOK_SECRET", "")).strip()
        self.chat_id = (chat_id or os.environ.get("LARK_CHAT_ID", "")).strip()
        self.min_interval_sec = min_interval_sec
        self._last_sent_ts = 0.0

    @property
    def enabled(self) -> bool:
        return bool(self.webhook_url or self.chat_id)

    def send_card(
        self,
        run_id: str,
        phase: str,
        status: str,
        metrics: dict[str, Any],
        alert: str | None = None,
        force: bool = False,
        save_preview_path: Path | None = None,
    ) -> bool:
        now = time.time()
        if not force and not alert and (now - self._last_sent_ts) < self.min_interval_sec:
            return False

        card_payload = build_lark_card(run_id, phase, status, metrics, alert=alert)
        if save_preview_path is not None:
            save_preview_path.parent.mkdir(parents=True, exist_ok=True)
            save_preview_path.write_text(json.dumps(card_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        if not self.enabled:
            return False

        try:
            if self.webhook_url:
                body = dict(card_payload)
                if self.webhook_secret:
                    ts = int(now)
                    body["timestamp"] = str(ts)
                    body["sign"] = _sign_feishu_webhook(ts, self.webhook_secret)
                req = urllib.request.Request(
                    self.webhook_url,
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json; charset=utf-8"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    resp.read()
                self._last_sent_ts = now
                return True

            if self.chat_id and shutil.which("lark-cli"):
                md = card_payload["card"]["elements"][0]["content"]
                subprocess.run(
                    ["lark-cli", "im", "+messages-send", "--chat-id", self.chat_id, "--text", md],
                    check=False,
                    timeout=8.0,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self._last_sent_ts = now
                return True
        except Exception as exc:
            print(f"[telemetry] Lark push skipped due to error: {exc}")
        return False


class TrainingTelemetry:
    """Rank-0 structured experiment telemetry writer + global runs registry + Lark bridge."""

    def __init__(
        self,
        out_dir: str | Path,
        run_id: str,
        phase: str,
        is_rank0: bool = True,
        lark_interval_sec: float = 300.0,
        mode: str = "all-race",
        strategy_tag: str = "sc-moe-former",
    ) -> None:
        self.results_root = Path(out_dir)
        self.out_dir = self.results_root / run_id
        self.run_id = run_id
        self.phase = phase
        self.mode = mode
        self.strategy_tag = strategy_tag
        self.is_rank0 = is_rank0
        self.lark = LarkReporter(min_interval_sec=lark_interval_sec)
        self.start_ts = time.time()

        if self.is_rank0:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.meta_path = self.out_dir / "run_meta.json"
            self.metrics_path = self.out_dir / "metrics.jsonl"
            self.evals_path = self.out_dir / "evals.jsonl"
            self.events_path = self.out_dir / "events.jsonl"
            self.status_path = self.out_dir / "status.json"
            self.card_preview_path = self.out_dir / "last_lark_card.json"
            self.runs_index_path = self.results_root / "runs_index.json"

    def _write_json_atomic(self, path: Path, obj: Any) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def _update_runs_index(self, summary: dict[str, Any]) -> None:
        if not self.is_rank0:
            return
        index: dict[str, Any] = {}
        if self.runs_index_path.exists():
            try:
                index = json.loads(self.runs_index_path.read_text(encoding="utf-8"))
            except Exception:
                index = {}
        prev = index.get(self.run_id, {})
        prev.update(summary)
        index[self.run_id] = prev
        self._write_json_atomic(self.runs_index_path, index)

    def write_meta(
        self,
        hyperparams: dict[str, Any],
        model_params: dict[str, Any] | None = None,
        dataset_summary: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not self.is_rank0:
            return
        gpu = get_gpu_telemetry()
        meta = {
            "schema_version": 2,
            "run_id": self.run_id,
            "phase": self.phase,
            "mode": self.mode,
            "strategy_tag": self.strategy_tag,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "hostname": socket.gethostname(),
            "git_commit": _get_git_commit(Path(__file__).resolve().parents[1]),
            "hardware": gpu,
            "hyperparams": hyperparams,
            "model_params": model_params or {},
            "dataset_summary": dataset_summary or {},
            "extra": extra or {},
        }
        self._write_json_atomic(self.meta_path, meta)
        self._update_runs_index(
            {
                "run_id": self.run_id,
                "phase": self.phase,
                "mode": self.mode,
                "strategy_tag": self.strategy_tag,
                "started_at": meta["started_at"],
                "hostname": meta["hostname"],
                "git_commit": meta["git_commit"],
                "status": "running",
                "log_dir": str(self.out_dir),
            }
        )
        self.log_event("run_started", f"Started {self.run_id} ({self.phase} / {self.mode})", {"strategy_tag": self.strategy_tag})

    def log_event(self, kind: str, message: str, data: dict[str, Any] | None = None) -> None:
        if not self.is_rank0:
            return
        row = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "elapsed_sec": round(time.time() - self.start_ts, 1),
            "run_id": self.run_id,
            "phase": self.phase,
            "kind": kind,
            "message": message,
            "data": data or {},
        }
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def log_eval(self, step: int, eval_name: str, metrics: dict[str, Any]) -> None:
        """Appends a policy-effectiveness evaluation snapshot (val loss, winrate matrix, Elo, APM)."""
        if not self.is_rank0:
            return
        row = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "elapsed_sec": round(time.time() - self.start_ts, 1),
            "run_id": self.run_id,
            "phase": self.phase,
            "mode": self.mode,
            "strategy_tag": self.strategy_tag,
            "step": step,
            "eval_name": eval_name,
            **metrics,
        }
        with self.evals_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def log(
        self,
        metrics: dict[str, Any],
        status: str = "running",
        alert: str | None = None,
        force_lark: bool = False,
    ) -> None:
        if not self.is_rank0:
            return
        gpu = get_gpu_telemetry()
        record = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "elapsed_sec": round(time.time() - self.start_ts, 1),
            "run_id": self.run_id,
            "phase": self.phase,
            "mode": self.mode,
            "strategy_tag": self.strategy_tag,
            "status": status,
            "gpu_count": gpu.get("gpu_count", 0),
            "gpu_mem_peak_gb": gpu.get("mem_peak_gb", 0.0),
            **metrics,
        }
        if alert:
            record["alert"] = alert

        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        self._write_json_atomic(self.status_path, record)
        self._update_runs_index(
            {
                "status": status,
                "updated_at": record["timestamp"],
                "step": record.get("step", 0),
                "total_steps": record.get("total_steps", 0),
                "latest_loss": record.get("loss"),
                "latest_acc_action_type": record.get("acc_action_type"),
                "steps_per_sec": record.get("steps_per_sec"),
            }
        )
        if alert:
            self.log_event("alert", alert, {"step": record.get("step", 0)})

        self.lark.send_card(
            run_id=self.run_id,
            phase=self.phase,
            status=status,
            metrics=record,
            alert=alert,
            force=force_lark,
            save_preview_path=self.card_preview_path,
        )
