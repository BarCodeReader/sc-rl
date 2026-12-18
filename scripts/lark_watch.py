"""CLI utility for testing Lark GPU notifications or running a sidecar status watcher."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.telemetry import LarkReporter


def cmd_test_webhook() -> None:
    reporter = LarkReporter(min_interval_sec=0.0)
    if not reporter.enabled:
        print("Set LARK_WEBHOOK_URL (and optional LARK_WEBHOOK_SECRET) or LARK_CHAT_ID first.")
        sys.exit(1)
    ok = reporter.send_card(
        run_id="connectivity-test",
        phase="phase0-check",
        status="running",
        metrics={
            "step": 100,
            "total_steps": 1000,
            "steps_per_sec": 5200.0,
            "loss": 1.2345,
            "acc_action_type": 0.68,
            "moe_balance_loss": 1.02,
            "gpu_count": 8,
            "gpu_mem_peak_gb": 18.4,
            "moe_usage": [0.125] * 8,
        },
        force=True,
    )
    print("Lark test notification sent!" if ok else "Failed to send Lark notification.")


def cmd_watch(status_file: Path, interval_sec: float) -> None:
    reporter = LarkReporter(min_interval_sec=interval_sec)
    print(f"[lark_watch] Watching {status_file} every {interval_sec}s (lark_enabled={reporter.enabled})")
    last_step = -1
    while True:
        if status_file.exists():
            try:
                data = json.loads(status_file.read_text(encoding="utf-8"))
                step = int(data.get("step", 0))
                status = str(data.get("status", "running"))
                alert = data.get("alert")
                if step != last_step or alert or status in ("completed", "error"):
                    reporter.send_card(
                        run_id=str(data.get("run_id", "sc-rl")),
                        phase=str(data.get("phase", "train")),
                        status=status,
                        metrics=data,
                        alert=alert,
                        force=bool(alert or status in ("completed", "error")),
                    )
                    last_step = step
                if status in ("completed", "error"):
                    break
            except Exception as exc:
                print(f"[lark_watch] Parse error: {exc}")
        time.sleep(min(15.0, interval_sec))


def main() -> None:
    parser = argparse.ArgumentParser(description="Lark GPU training telemetry watcher & tester.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("test-webhook", help="Send a test training card via LARK_WEBHOOK_URL or LARK_CHAT_ID")
    w = sub.add_parser("watch", help="Tail results/<run>/status.json and periodically push to Lark")
    w.add_argument("--status-file", type=Path, required=True)
    w.add_argument("--interval-sec", type=float, default=300.0)
    args = parser.parse_args()

    if args.cmd == "test-webhook":
        cmd_test_webhook()
    elif args.cmd == "watch":
        cmd_watch(args.status_file, args.interval_sec)


if __name__ == "__main__":
    main()
