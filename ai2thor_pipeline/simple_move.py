#!/usr/bin/env python3
"""
Simple iTHOR movement demo using documented navigation actions.

Records first-person video from event.frame (offscreen render per step).
See: https://ai2thor.allenai.org/ithor/documentation/navigation
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from thor_utils import (
    agent_pose,
    get_reachable_positions,
    make_controller,
    output_root,
    teleport,
)
from video_utils import finalize_mp4, probe_video, rgb_to_bgr_uint8

FPS = 10.0


@dataclass
class ScriptStep:
    action: str
    kwargs: dict[str, Any]
    repeat: int = 1


def build_action_script(steps_per_side: int) -> list[ScriptStep]:
    """Deterministic look-around + square patrol using documented nav actions."""
    script: list[ScriptStep] = [
        ScriptStep("LookDown", {"degrees": 30}, repeat=1),
        ScriptStep("RotateRight", {}, repeat=24),  # 360° at 15°/step
    ]
    for side in range(4):
        script.append(ScriptStep("MoveAhead", {}, repeat=steps_per_side))
        script.append(ScriptStep("RotateRight", {}, repeat=6))  # 90° turn
    # Show remaining documented movement directions
    script.extend(
        [
            ScriptStep("MoveBack", {}, repeat=3),
            ScriptStep("RotateLeft", {}, repeat=6),
            ScriptStep("MoveLeft", {}, repeat=3),
            ScriptStep("RotateRight", {}, repeat=6),
            ScriptStep("MoveRight", {}, repeat=3),
            ScriptStep("LookUp", {"degrees": 30}, repeat=1),
            ScriptStep("Pass", {}, repeat=5),  # hold final view
        ]
    )
    return script


def pick_central_reachable(reachable: list[dict[str, float]]) -> dict[str, float] | None:
    """Pick a reachable point near the centroid of all reachable positions."""
    if not reachable:
        return None
    cx = sum(p["x"] for p in reachable) / len(reachable)
    cz = sum(p["z"] for p in reachable) / len(reachable)
    best = min(reachable, key=lambda p: (p["x"] - cx) ** 2 + (p["z"] - cz) ** 2)
    return best


def write_frame(writer: cv2.VideoWriter | None, frame) -> cv2.VideoWriter:
    bgr = rgb_to_bgr_uint8(frame)
    if writer is None:
        hh, ww = bgr.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(_pending_video_path), fourcc, FPS, (ww, hh))
    writer.write(bgr)
    return writer


# Set by main() before write_frame is called (VideoWriter needs path at init).
_pending_video_path: Path = Path("simple_move.mp4")


def run_script(
    controller,
    script: list[ScriptStep],
    video_path: Path,
) -> tuple[int, int, int, cv2.VideoWriter | None]:
    """Execute script; return (frames_written, actions_ok, actions_fail, writer)."""
    global _pending_video_path
    _pending_video_path = video_path

    writer: cv2.VideoWriter | None = None
    frames = 0
    ok_count = 0
    fail_count = 0
    step_idx = 0

    for entry in script:
        for _ in range(entry.repeat):
            if entry.kwargs:
                event = controller.step(action=entry.action, **entry.kwargs)
            else:
                event = controller.step(action=entry.action)

            success = bool(event.metadata.get("lastActionSuccess", True))
            if success:
                ok_count += 1
            else:
                fail_count += 1
                print(
                    f"  [step {step_idx}] {entry.action} failed: "
                    f"{event.metadata.get('errorMessage', 'unknown')}"
                )

            if event.frame is not None:
                writer = write_frame(writer, event.frame)
                frames += 1

            step_idx += 1

    return frames, ok_count, fail_count, writer


def extract_sample_frames(video_path: Path, out_dir: Path, indices: list[int]) -> list[Path]:
    """Save PNG stills at given frame indices for quick visual verification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    saved: list[Path] = []
    frame_i = 0
    want = set(indices)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_i in want:
            p = out_dir / f"frame_{frame_i:04d}.png"
            cv2.imwrite(str(p), frame)
            saved.append(p)
        frame_i += 1
    cap.release()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simple iTHOR scripted movement demo + FPV video."
    )
    parser.add_argument("--scene", default="FloorPlan1")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--steps-per-side", type=int, default=6)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output mp4 (default: output_ai2thor/simple_move_<scene>.mp4).",
    )
    args = parser.parse_args()

    scene = args.scene
    out_path = args.output or (output_root() / f"simple_move_{scene}.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = out_path.parent / f"simple_move_{scene}_frames"

    script = build_action_script(args.steps_per_side)
    total_actions = sum(s.repeat for s in script)
    print(f"Scene: {scene} | scripted actions: {total_actions} | output: {out_path}")

    controller = None
    writer: cv2.VideoWriter | None = None
    try:
        controller = make_controller(
            scene,
            headless=args.headless,
            width=args.width,
            height=args.height,
            render_depth=False,
        )

        reachable = get_reachable_positions(controller)
        start = pick_central_reachable(reachable)
        if start:
            teleport(
                controller,
                float(start["x"]),
                float(start["y"]),
                float(start["z"]),
                yaw=0.0,
            )
            x, z, yaw = agent_pose(controller.last_event)
            print(f"[SPAWN] central reachable ({x:.2f}, {z:.2f}) yaw={yaw:.0f}°")
        else:
            print("[WARN] No reachable positions; using default spawn.")

        frames, ok_count, fail_count, writer = run_script(controller, script, out_path)
    finally:
        if writer is not None:
            writer.release()
        if controller is not None:
            controller.stop()

    if not out_path.is_file() or frames == 0:
        print("FAIL: no video frames written.")
        sys.exit(1)

    finalize_mp4(out_path)
    probe = probe_video(out_path)

    # Sample frames at ~25%, 50%, 75% of clip
    sample_idx = [max(0, int(frames * f) - 1) for f in (0.25, 0.5, 0.75)]
    samples = extract_sample_frames(out_path, frames_dir, sample_idx)

    summary = {
        "scene": scene,
        "frames_written": frames,
        "actions_ok": ok_count,
        "actions_fail": fail_count,
        "video": probe,
        "sample_frames": [str(p.relative_to(output_root().parent)) for p in samples],
        "output_mp4": str(out_path.relative_to(output_root().parent)),
    }
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 60)
    print("SUMMARY")
    print(f"  Frames:   {frames}")
    print(f"  Actions:  {ok_count} ok, {fail_count} failed")
    print(f"  Video:    {out_path}")
    print(f"  Probe:    {probe}")
    if samples:
        print(f"  Samples:  {', '.join(p.name for p in samples)}")
    print(f"  Success:  {probe.get('frame_count', 0) > 0 and probe.get('duration', 0) > 0}")
    print("=" * 60)

    if probe.get("frame_count", 0) <= 0 or probe.get("duration", 0) <= 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
