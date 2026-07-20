#!/usr/bin/env python3
"""
Unity PhysX hazard demos for AI2-THOR (Python action-dispatch only).

Produces MP4 video examples for proposal SIM-04 effects:
  - falling / impact-like object dynamics
  - blocked-passage obstruction
  - smoke / visibility degradation (image-space overlay)

See ai2thor_pipeline/UNITY_PHYSICS.md for the API-vs-Unity-C# boundary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hazard_utils import (
    FPS,
    PHYSICS_TIMESTEP,
    apply_fog_overlay,
    capture_event_frame,
    diff_states,
    extract_sample_frames,
    find_moveahead_success_pose,
    find_object,
    hazard_artifact_paths,
    move_object,
    object_state_snapshot,
    pause_physics,
    pickup_objects,
    point_ahead,
    set_pending_video_path,
    settle_physics,
    step_and_capture,
    stepped_physics_capture,
    unpause_physics,
    visibility_metric_from_density,
)
from thor_utils import get_reachable_positions, make_controller, output_root, teleport
from video_utils import finalize_mp4, probe_video

FALLING_OBJECT_TYPES = ["Apple", "Bread", "Cup"]
BLOCKER_OBJECT_TYPE = "Stool"
SMOKE_ROTATE_STEPS = 8
SMOKE_HOLD_STEPS = 40


def _write_summary(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _finalize_demo(
    video_path: Path,
    summary_path: Path,
    frames_dir: Path,
    frames_written: int,
    payload: dict[str, Any],
    writer: cv2.VideoWriter | None = None,
) -> dict[str, Any]:
    if writer is not None:
        writer.release()

    if not video_path.is_file() or frames_written <= 0:
        raise RuntimeError(f"No video frames written to {video_path}")

    finalize_mp4(video_path)
    probe = probe_video(video_path)
    sample_idx = [max(0, int(frames_written * frac) - 1) for frac in (0.25, 0.5, 0.75)]
    samples = extract_sample_frames(video_path, frames_dir, sample_idx)

    summary = {
        **payload,
        "frames_written": frames_written,
        "video": probe,
        "sample_frames": [str(p.relative_to(output_root().parent)) for p in samples],
        "output_mp4": str(video_path.relative_to(output_root().parent)),
    }
    _write_summary(summary_path, summary)
    return summary


def run_falling_demo(
    controller,
    *,
    scene: str,
    video_path: Path,
    summary_path: Path,
    frames_dir: Path,
    physics_steps: int = 50,
) -> dict[str, Any]:
    """Drop held objects and apply impulses; capture PhysX integration."""
    set_pending_video_path(video_path)
    writer: cv2.VideoWriter | None = None
    frames_written = 0

    controller.reset(scene)
    teleport(controller, -0.6, 0.901, 0.2, yaw=180.0)
    event, writer, n = step_and_capture(controller, writer, "Pass")
    frames_written += n

    before = object_state_snapshot(controller.last_event)
    picked = pickup_objects(controller, FALLING_OBJECT_TYPES)

    event, writer, n = step_and_capture(controller, writer, "LookDown", degrees=25)
    frames_written += n

    pause_physics(controller)
    drop_results: list[dict[str, Any]] = []
    for _ in picked:
        event, writer, n = step_and_capture(controller, writer, "DropHandObject")
        frames_written += n
        drop_results.append(
            {
                "success": bool(event.metadata.get("lastActionSuccess", False)),
                "error": event.metadata.get("errorMessage", ""),
            }
        )

    bottle = find_object(controller.last_event, object_type="Bottle")
    break_result: dict[str, Any] | None = None
    if bottle is not None:
        event = controller.step(
            action="BreakObject",
            objectId=bottle["objectId"],
            forceAction=True,
        )
        break_result = {
            "objectType": "Bottle",
            "success": bool(event.metadata.get("lastActionSuccess", False)),
            "error": event.metadata.get("errorMessage", ""),
        }
        writer, n = capture_event_frame(writer, event)
        frames_written += n

    for object_type in ("Pan", "Pot"):
        obj = find_object(controller.last_event, object_type=object_type)
        if obj is None:
            continue
        event = controller.step(
            action="TouchThenApplyForce",
            objectId=obj["objectId"],
            direction={"x": 0.0, "y": 0.0, "z": 1.0},
            forceMagnitude=180.0,
            forceAction=True,
        )
        drop_results.append(
            {
                "objectType": object_type,
                "action": "TouchThenApplyForce",
                "success": bool(event.metadata.get("lastActionSuccess", False)),
            }
        )

    event, writer, n = stepped_physics_capture(
        controller,
        physics_steps,
        writer=writer,
        ensure_paused=False,
    )
    frames_written += n
    unpause_physics(controller)

    after = object_state_snapshot(event)
    changes = diff_states(before, after)

    payload = {
        "demo": "falling_impact",
        "scene": scene,
        "physics_backend": "Unity PhysX via PausePhysicsAutoSim + AdvancePhysicsStep",
        "physics_timestep_s": PHYSICS_TIMESTEP,
        "picked_object_ids": picked,
        "drop_results": drop_results,
        "break_result": break_result,
        "state_changes": changes[:12],
        "num_state_changes": len(changes),
        "feasibility": {
            "can_render": True,
            "can_alter_simulator_state": len(changes) > 0,
            "robot_can_sense_consequence": True,
            "changes_planning_or_task_success": True,
        },
        "unity_side_code_required": False,
    }
    return _finalize_demo(
        video_path, summary_path, frames_dir, frames_written, payload, writer
    )


def run_blocked_passage_demo(
    controller,
    *,
    scene: str,
    video_path: Path,
    summary_path: Path,
    frames_dir: Path,
    blocker_distance_m: float = 0.35,
) -> dict[str, Any]:
    """Place a movable object in the agent path and show MoveAhead failure."""
    set_pending_video_path(video_path)
    writer: cv2.VideoWriter | None = None
    frames_written = 0

    controller.reset(scene)
    pose = find_moveahead_success_pose(controller)
    if pose is None:
        raise RuntimeError("Could not find a pose where MoveAhead succeeds.")

    start_pos, yaw = pose
    teleport(
        controller,
        float(start_pos["x"]),
        float(start_pos["y"]),
        float(start_pos["z"]),
        yaw=yaw,
    )
    reachable_before = len(get_reachable_positions(controller))

    event, writer, n = step_and_capture(controller, writer, "Pass")
    frames_written += n
    move_before = controller.step(action="MoveAhead")
    move_before_ok = bool(move_before.metadata.get("lastActionSuccess", False))
    writer, n = capture_event_frame(writer, move_before)
    frames_written += n

    teleport(
        controller,
        float(start_pos["x"]),
        float(start_pos["y"]),
        float(start_pos["z"]),
        yaw=yaw,
    )

    blocker = find_object(controller.last_event, object_type=BLOCKER_OBJECT_TYPE)
    if blocker is None:
        raise RuntimeError(f"No {BLOCKER_OBJECT_TYPE} found to block passage.")

    ahead = point_ahead(start_pos, yaw, blocker_distance_m)
    ahead["y"] = float(blocker["position"]["y"])
    move_event = move_object(controller, blocker, ahead)
    if not move_event.metadata.get("lastActionSuccess", False):
        raise RuntimeError(
            f"Failed to move blocker: {move_event.metadata.get('errorMessage', 'unknown')}"
        )

    settle_physics(controller, steps=15)
    reachable_after = len(get_reachable_positions(controller))

    event, writer, n = step_and_capture(controller, writer, "Pass")
    frames_written += n
    move_after = controller.step(action="MoveAhead")
    move_after_ok = bool(move_after.metadata.get("lastActionSuccess", False))
    writer, n = capture_event_frame(writer, move_after)
    frames_written += n

    for _ in range(6):
        event, writer, n = step_and_capture(controller, writer, "RotateRight")
        frames_written += n

    payload = {
        "demo": "blocked_passage",
        "scene": scene,
        "physics_backend": "Unity PhysX via SetObjectPoses + AdvancePhysicsStep",
        "agent_start": {"position": start_pos, "yaw_deg": yaw},
        "blocker_object_type": BLOCKER_OBJECT_TYPE,
        "blocker_position": ahead,
        "moveahead_before": move_before_ok,
        "moveahead_after": move_after_ok,
        "passage_blocked": move_before_ok and not move_after_ok,
        "reachable_count_before": reachable_before,
        "reachable_count_after": reachable_after,
        "feasibility": {
            "can_render": True,
            "can_alter_simulator_state": True,
            "robot_can_sense_consequence": True,
            "changes_planning_or_task_success": move_before_ok and not move_after_ok,
        },
        "unity_side_code_required": False,
    }
    return _finalize_demo(
        video_path, summary_path, frames_dir, frames_written, payload, writer
    )


def run_smoke_demo(
    controller,
    *,
    scene: str,
    video_path: Path,
    summary_path: Path,
    frames_dir: Path,
    max_density: float = 0.85,
    total_steps: int = 60,
) -> dict[str, Any]:
    """Grow an image-space fog overlay to simulate visibility degradation."""
    set_pending_video_path(video_path)
    writer: cv2.VideoWriter | None = None
    frames_written = 0
    visibility_trace: list[dict[str, float]] = []

    controller.reset(scene)
    teleport(controller, 0.0, 0.901, 0.5, yaw=90.0)

    for step_idx in range(total_steps):
        density = max_density * (step_idx / max(total_steps - 1, 1))
        visibility = visibility_metric_from_density(density)
        visibility_trace.append({"step": step_idx, "density": round(density, 4), "visibility": visibility})

        if step_idx < SMOKE_ROTATE_STEPS:
            event, writer, n = step_and_capture(
                controller,
                writer,
                "RotateRight",
                postprocess=lambda frame, d=density: apply_fog_overlay(frame, d),
            )
        elif step_idx < SMOKE_ROTATE_STEPS + SMOKE_HOLD_STEPS:
            event, writer, n = step_and_capture(
                controller,
                writer,
                "Pass",
                postprocess=lambda frame, d=density: apply_fog_overlay(frame, d),
            )
        else:
            event, writer, n = step_and_capture(
                controller,
                writer,
                "MoveBack",
                postprocess=lambda frame, d=density: apply_fog_overlay(frame, d),
            )
        frames_written += n

    payload = {
        "demo": "smoke_visibility",
        "scene": scene,
        "physics_backend": "None (post-processed RGB overlay; true volumetric smoke needs Unity build)",
        "max_density": max_density,
        "visibility_start": visibility_trace[0]["visibility"] if visibility_trace else 1.0,
        "visibility_end": visibility_trace[-1]["visibility"] if visibility_trace else 0.0,
        "visibility_trace_sample": visibility_trace[:: max(1, len(visibility_trace) // 8)],
        "feasibility": {
            "can_render": True,
            "can_alter_simulator_state": False,
            "robot_can_sense_consequence": True,
            "changes_planning_or_task_success": True,
        },
        "unity_side_code_required": True,
        "unity_side_note": "Volumetric smoke/particle systems require custom Unity C# in a rebuilt AI2-THOR build.",
    }
    return _finalize_demo(
        video_path, summary_path, frames_dir, frames_written, payload, writer
    )


DEMO_RUNNERS = {
    "falling": run_falling_demo,
    "blocked": run_blocked_passage_demo,
    "smoke": run_smoke_demo,
}


def run_demo(name: str, controller, scene: str, **kwargs) -> dict[str, Any]:
    paths = hazard_artifact_paths(scene, name)
    runner = DEMO_RUNNERS[name]
    return runner(
        controller,
        scene=scene,
        video_path=paths["video"],
        summary_path=paths["summary"],
        frames_dir=paths["frames_dir"],
        **kwargs,
    )


def print_summary(summary: dict[str, Any]) -> None:
    print("=" * 60)
    print(f"DEMO: {summary.get('demo')} | scene: {summary.get('scene')}")
    print(f"  Video:    {summary.get('output_mp4')}")
    print(f"  Frames:   {summary.get('frames_written')}")
    print(f"  Probe:    {summary.get('video')}")
    feasibility = summary.get("feasibility") or {}
    print(
        "  Feasibility:",
        ", ".join(f"{k}={v}" for k, v in feasibility.items()),
    )
    if "passage_blocked" in summary:
        print(f"  Passage blocked: {summary['passage_blocked']}")
    if "num_state_changes" in summary:
        print(f"  State changes: {summary['num_state_changes']}")
    if "visibility_end" in summary:
        print(
            f"  Visibility: {summary.get('visibility_start')} -> {summary.get('visibility_end')}"
        )
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI2-THOR Unity PhysX hazard demo videos (SIM-04 prototypes)."
    )
    parser.add_argument(
        "demo",
        choices=["falling", "blocked", "smoke", "all"],
        help="Which hazard demo to run.",
    )
    parser.add_argument("--scene", default="FloorPlan1")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--physics-steps", type=int, default=50)
    parser.add_argument("--smoke-steps", type=int, default=60)
    args = parser.parse_args()

    demos = ["falling", "blocked", "smoke"] if args.demo == "all" else [args.demo]
    controller = None
    summaries: list[dict[str, Any]] = []
    try:
        controller = make_controller(
            args.scene,
            headless=args.headless,
            width=args.width,
            height=args.height,
            render_depth=False,
        )
        for name in demos:
            print(f"\nRunning {name} demo on {args.scene}...")
            kwargs: dict[str, Any] = {}
            if name == "falling":
                kwargs["physics_steps"] = args.physics_steps
            if name == "smoke":
                kwargs["total_steps"] = args.smoke_steps
            summary = run_demo(name, controller, args.scene, **kwargs)
            summaries.append(summary)
            print_summary(summary)
    finally:
        if controller is not None:
            controller.stop()

    failed = [
        s
        for s in summaries
        if (s.get("video") or {}).get("frame_count", 0) <= 0
        or (s.get("video") or {}).get("duration", 0) <= 0
    ]
    if failed:
        print("FAIL: one or more demos produced empty videos.")
        sys.exit(1)


if __name__ == "__main__":
    main()
