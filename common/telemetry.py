"""Structured GPU training telemetry and Lark (Feishu) real-time notification bridge.

Enables remote Lumios 8xH100 training jobs to push concise progress cards and anomaly
alerts (NaN / OOM / throughput drop / MoE collapse) to a Lark group chat via:
  1. Feishu Custom Bot Webhook (`LARK_WEBHOOK_URL`, optional `LARK_WEBHOOK_SECRET`), OR
  2. `lark-cli im +messages-send` (`LARK_CHAT_ID`) if lark-cli is installed on the host.

Also writes atomic `status.json` + append-only `metrics.jsonl` locally so sidecar watchers
or an AI agent reading the Lark group can inspect exact training state in real time.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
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
        lines.append(
            f"**Loss**: `{metrics['loss']:.4f}` | "
            f"**ActionTop1**: `{metrics.get('acc_action_type', 0) * 100:.1f}%` | "
            f"**MoE Bal**: `{metrics.get('moe_balance_loss', 0):.3f}`"
        )
    if "vtrace_loss" in metrics:
        lines.append(
            f"**RL Loss**: vtrace=`{metrics['vtrace_loss']:.4f}`, upgo=`{metrics.get('upgo_loss', 0):.4f}`, "
            f"kl=`{metrics.get('kl_loss', 0):.4f}`, val=`{metrics.get('value_loss', 0):.4f}`"
        )
    if "gpu_mem_peak_gb" in metrics:
        lines.append(f"**GPU Peak VRAM**: `{metrics['gpu_mem_peak_gb']} GB` (x{metrics.get('gpu_count', 1)})")
    if "moe_usage" in metrics and isinstance(metrics["moe_usage"], list):
        usage_str = ", ".join(f"E{i}:{v * 100:.0f}%" for i, v in enumerate(metrics["moe_usage"]))
        lines.append(f"**MoE Routing**: `{usage_str}`")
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
        "steps_per_sec": metrics.get("steps_per_sec"),
        "acc_action_type": metrics.get("acc_action_type"),
        "moe_balance_loss": metrics.get("moe_balance_loss"),
        "alert": alert,
    }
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
    """Rank-0 telemetry writer (JSONL + atomic status.json + periodic Lark cards)."""

    def __init__(
        self,
        out_dir: str | Path,
        run_id: str,
        phase: str,
        is_rank0: bool = True,
        lark_interval_sec: float = 300.0,
    ) -> None:
        self.out_dir = Path(out_dir) / run_id
        self.run_id = run_id
        self.phase = phase
        self.is_rank0 = is_rank0
        self.lark = LarkReporter(min_interval_sec=lark_interval_sec)
        self.start_ts = time.time()

        if self.is_rank0:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.metrics_path = self.out_dir / "metrics.jsonl"
            self.status_path = self.out_dir / "status.json"
            self.card_preview_path = self.out_dir / "last_lark_card.json"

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
            "status": status,
            "gpu_count": gpu.get("gpu_count", 0),
            "gpu_mem_peak_gb": gpu.get("mem_peak_gb", 0.0),
            **metrics,
        }
        if alert:
            record["alert"] = alert

        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        tmp_path = self.status_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(self.status_path)

        self.lark.send_card(
            run_id=self.run_id,
            phase=self.phase,
            status=status,
            metrics=record,
            alert=alert,
            force=force_lark,
            save_preview_path=self.card_preview_path,
        )
