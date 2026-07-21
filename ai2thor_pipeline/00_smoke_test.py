#!/usr/bin/env python3
"""
SIM-01: one-command reset / step / render smoke test for AI2-THOR.

Verifies the pinned ai2thor + Unity build, resets a scene, executes a short
fixed action sequence while capturing FPV frames, and writes MP4 + log + summary
evidence under output_ai2thor/smoke_test/.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hazard_utils import (
    FPS,
    capture_event_frame,
    extract_sample_frames,
    set_pending_video_path,
)
from thor_utils import make_controller, output_root
from video_utils import finalize_mp4, probe_video

EXPECTED_AI2THOR = "5.0.0"
EXPECTED_COMMIT = "f0825767cd50d69f666c7f282e54abfe58f1e917"
EXPECTED_PYTHON = (3, 12)

SMOKE_ACTIONS = ("RotateRight", "MoveAhead", "RotateLeft", "Pass")


class SmokeLog:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.lines: list[str] = []

    def write(self, message: str) -> None:
        print(message)
        self.lines.append(message)

    def flush(self) -> None:
        self.log_path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def smoke_output_dir() -> Path:
    path = output_root() / "smoke_test"
    path.mkdir(parents=True, exist_ok=True)
    return path


def artifact_paths(scene: str) -> dict[str, Path]:
    root = smoke_output_dir()
    stem = f"smoke_test_{scene}"
    return {
        "video": root / f"{stem}.mp4",
        "summary": root / f"{stem}.summary.json",
        "log": root / f"{stem}.log",
        "frames_dir": root / f"{stem}_frames",
    }


def read_environment() -> dict[str, Any]:
    import ai2thor
    import ai2thor.build as build
    import platform

    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "ai2thor_version": ai2thor.__version__,
        "unity_commit_id": getattr(build, "COMMIT_ID", None),
        "expected_ai2thor": EXPECTED_AI2THOR,
        "expected_commit": EXPECTED_COMMIT,
        "expected_python": list(EXPECTED_PYTHON),
    }


def verify_environment(env: dict[str, Any], log: SmokeLog) -> list[str]:
    errors: list[str] = []

    py_parts = tuple(int(x) for x in env["python_version"].split(".")[:2])
    if py_parts != EXPECTED_PYTHON:
        log.write(
            f"WARN: Python {env['python_version']} != expected "
            f"{EXPECTED_PYTHON[0]}.{EXPECTED_PYTHON[1]}.x"
        )

    if env["ai2thor_version"] != EXPECTED_AI2THOR:
        errors.append(
            f"ai2thor version mismatch: got {env['ai2thor_version']}, "
            f"expected {EXPECTED_AI2THOR}"
        )

    if env["unity_commit_id"] != EXPECTED_COMMIT:
        errors.append(
            f"Unity COMMIT_ID mismatch: got {env['unity_commit_id']}, "
            f"expected {EXPECTED_COMMIT}"
        )

    log.write(f"Python:  {env['python_version']} ({env['machine']})")
    log.write(f"ai2thor: {env['ai2thor_version']}")
    log.write(f"Unity:   {env['unity_commit_id']}")
    return errors


def run_smoke_test(
    scene: str,
    *,
    headless: bool = False,
    width: int = 640,
    height: int = 480,
) -> dict[str, Any]:
    paths = artifact_paths(scene)
    log = SmokeLog(paths["log"])
    env = read_environment()
    errors = verify_environment(env, log)

    if errors:
        for err in errors:
            log.write(f"FAIL: {err}")
        log.flush()
        raise RuntimeError("; ".join(errors))

    log.write(f"Scene: {scene}")
    log.write(f"Resolution: {width}x{height}  headless={headless}")

    controller = None
    writer: cv2.VideoWriter | None = None
    frames_written = 0
    action_trace: list[dict[str, Any]] = []
    frame_shape: list[int] | None = None

    try:
        controller = make_controller(
            scene,
            headless=headless,
            width=width,
            height=height,
            render_depth=False,
        )
        reset_event = controller.reset(scene)
        reset_ok = bool(reset_event.metadata.get("lastActionSuccess", False))
        log.write(f"Reset: lastActionSuccess={reset_ok}")
        if not reset_ok:
            raise RuntimeError("controller.reset() failed")

        set_pending_video_path(paths["video"])
        for action in SMOKE_ACTIONS:
            event = controller.step(action=action)
            ok = bool(event.metadata.get("lastActionSuccess", False))
            action_trace.append({"action": action, "success": ok})
            log.write(f"Step {action}: lastActionSuccess={ok}")
            if event.frame is not None:
                shape = list(event.frame.shape)
                if frame_shape is None:
                    frame_shape = shape
                if len(shape) != 3 or shape[2] < 3:
                    raise RuntimeError(f"Unexpected frame shape: {shape}")
            writer, n = capture_event_frame(writer, event)
            frames_written += n

        if writer is not None:
            writer.release()
            writer = None

        if frames_written <= 0:
            raise RuntimeError("No frames captured from event.frame")

        finalize_mp4(paths["video"])
        probe = probe_video(paths["video"])
        if probe.get("frame_count", 0) <= 0:
            raise RuntimeError(f"Video probe failed or empty: {probe}")

        samples = extract_sample_frames(paths["video"], paths["frames_dir"], [0])
        log.write(f"Frames written: {frames_written}")
        log.write(f"Frame shape: {frame_shape}")
        log.write(f"Video probe: {probe}")
        log.write("PASS: reset/step/render smoke test")

        summary = {
            "task": "SIM-01",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "scene": scene,
            "environment": env,
            "reset_success": reset_ok,
            "actions": action_trace,
            "frames_written": frames_written,
            "frame_shape": frame_shape,
            "video_fps": FPS,
            "video": probe,
            "output_mp4": str(paths["video"].relative_to(output_root().parent)),
            "output_log": str(paths["log"].relative_to(output_root().parent)),
            "sample_frames": [
                str(p.relative_to(output_root().parent)) for p in samples
            ],
            "status": "pass",
        }
        paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log.flush()
        return summary
    finally:
        if writer is not None:
            writer.release()
        if controller is not None:
            controller.stop()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SIM-01 smoke test: lock check, reset, step, render."
    )
    parser.add_argument("--scene", default="FloorPlan1")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    try:
        summary = run_smoke_test(
            args.scene,
            headless=args.headless,
            width=args.width,
            height=args.height,
        )
        print("=" * 64)
        print(f"SIM-01 PASS | scene={summary['scene']}")
        print(f"  Video:  {summary['output_mp4']}")
        print(f"  Log:    {summary['output_log']}")
        print(f"  Probe:  {summary['video']}")
        print("=" * 64)
    except Exception as exc:
        print(f"SIM-01 FAIL: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
