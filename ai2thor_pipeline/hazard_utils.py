"""Shared helpers for AI2-THOR Unity PhysX hazard demos."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from thor_utils import agent_pose, output_root
from video_utils import rgb_to_bgr_uint8

PHYSICS_TIMESTEP = 0.05
FPS = 10.0
FOG_COLOR_BGR = (180, 180, 190)


def hazard_output_dir() -> Path:
    path = output_root() / "hazards"
    path.mkdir(parents=True, exist_ok=True)
    return path


def hazard_artifact_paths(scene: str, demo_name: str) -> dict[str, Path]:
    root = hazard_output_dir()
    return {
        "video": root / f"{demo_name}_{scene}.mp4",
        "summary": root / f"{demo_name}_{scene}.summary.json",
        "frames_dir": root / f"{demo_name}_{scene}_frames",
    }


def make_video_writer(path: Path, frame) -> cv2.VideoWriter:
    bgr = rgb_to_bgr_uint8(frame)
    height, width = bgr.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(path), fourcc, FPS, (width, height))


def write_frame(writer: cv2.VideoWriter, frame) -> None:
    writer.write(rgb_to_bgr_uint8(frame))


def capture_event_frame(
    writer: cv2.VideoWriter | None,
    event,
    *,
    postprocess: Callable[[Any], Any] | None = None,
) -> tuple[cv2.VideoWriter | None, int]:
    if event.frame is None:
        return writer, 0
    frame = event.frame
    if postprocess is not None:
        frame = postprocess(frame)
    if writer is None:
        writer = make_video_writer(_pending_video_path, frame)
    write_frame(writer, frame)
    return writer, 1


_pending_video_path: Path = Path("hazard_demo.mp4")


def set_pending_video_path(path: Path) -> None:
    global _pending_video_path
    _pending_video_path = path


def pause_physics(controller):
    return controller.step(action="PausePhysicsAutoSim")


def unpause_physics(controller):
    return controller.step(action="UnpausePhysicsAutoSim")


def advance_physics(controller, time_step: float = PHYSICS_TIMESTEP):
    return controller.step(action="AdvancePhysicsStep", timeStep=float(time_step))


def stepped_physics_capture(
    controller,
    n_steps: int,
    *,
    time_step: float = PHYSICS_TIMESTEP,
    writer: cv2.VideoWriter | None = None,
    postprocess: Callable[[Any], Any] | None = None,
    ensure_paused: bool = True,
):
    """Advance Unity PhysX manually and capture one frame per step."""
    event = controller.last_event
    if ensure_paused:
        event = pause_physics(controller)
    frames = 0
    for _ in range(n_steps):
        event = advance_physics(controller, time_step)
        writer, n = capture_event_frame(writer, event, postprocess=postprocess)
        frames += n
    return event, writer, frames


def object_state_snapshot(event) -> dict[str, dict[str, Any]]:
    """Capture position and dynamic flags for all scene objects."""
    snap: dict[str, dict[str, Any]] = {}
    for obj in event.metadata.get("objects") or []:
        pos = obj.get("position") or {}
        snap[obj["objectId"]] = {
            "objectType": obj.get("objectType"),
            "name": obj.get("name"),
            "x": float(pos.get("x", 0.0)),
            "y": float(pos.get("y", 0.0)),
            "z": float(pos.get("z", 0.0)),
            "isMoving": bool(obj.get("isMoving", False)),
            "isBroken": bool(obj.get("isBroken", False)),
            "visible": bool(obj.get("visible", False)),
        }
    return snap


def diff_states(
    before: dict[str, dict[str, Any]],
    after: dict[str, dict[str, Any]],
    *,
    min_position_delta_m: float = 0.05,
) -> list[dict[str, Any]]:
    """Return objects whose pose or dynamic flags changed."""
    changes: list[dict[str, Any]] = []
    for object_id, after_state in after.items():
        before_state = before.get(object_id)
        if before_state is None:
            continue
        dx = after_state["x"] - before_state["x"]
        dy = after_state["y"] - before_state["y"]
        dz = after_state["z"] - before_state["z"]
        pos_delta = math.sqrt(dx * dx + dy * dy + dz * dz)
        flag_changed = (
            after_state["isMoving"] != before_state["isMoving"]
            or after_state["isBroken"] != before_state["isBroken"]
        )
        if pos_delta >= min_position_delta_m or flag_changed:
            changes.append(
                {
                    "objectId": object_id,
                    "objectType": after_state.get("objectType"),
                    "position_delta_m": round(pos_delta, 4),
                    "before": before_state,
                    "after": after_state,
                }
            )
    changes.sort(key=lambda item: item["position_delta_m"], reverse=True)
    return changes


def apply_fog_overlay(frame, density: float):
    """Composite image-space fog; density in [0, 1]."""
    density = float(np.clip(density, 0.0, 1.0))
    if density <= 0.0:
        return frame
    arr = np.asarray(frame, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected HxWxC frame, got {arr.shape}")
    fog = np.full(arr.shape, FOG_COLOR_BGR[::-1], dtype=np.float32)
    blended = arr * (1.0 - density) + fog * density
    return np.clip(blended, 0, 255).astype(np.uint8)


def visibility_metric_from_density(density: float) -> float:
    """Simple visibility/confidence score used by the smoke demo."""
    return round(max(0.0, 1.0 - float(density)), 4)


def find_objects(event, *, object_type: str | None = None, predicate=None) -> list[dict[str, Any]]:
    objs = list(event.metadata.get("objects") or [])
    if object_type is not None:
        objs = [o for o in objs if o.get("objectType") == object_type]
    if predicate is not None:
        objs = [o for o in objs if predicate(o)]
    return objs


def find_object(event, *, object_type: str, index: int = 0) -> dict[str, Any] | None:
    matches = find_objects(event, object_type=object_type)
    if not matches:
        return None
    return matches[min(index, len(matches) - 1)]


def move_object(
    controller,
    obj: dict[str, Any],
    position: dict[str, float],
    rotation: dict[str, float] | None = None,
):
    """Reposition an existing object via SetObjectPoses (PhysX-aware)."""
    rot = rotation or obj.get("rotation") or {"x": 0.0, "y": 0.0, "z": 0.0}
    return controller.step(
        action="SetObjectPoses",
        objectPoses=[
            {
                "objectName": obj["name"],
                "position": {
                    "x": float(position["x"]),
                    "y": float(position.get("y", obj["position"]["y"])),
                    "z": float(position["z"]),
                },
                "rotation": {
                    "x": float(rot.get("x", 0.0)),
                    "y": float(rot.get("y", 0.0)),
                    "z": float(rot.get("z", 0.0)),
                },
            }
        ],
    )


def settle_physics(controller, steps: int = 12):
    pause_physics(controller)
    event, _, _ = stepped_physics_capture(
        controller,
        steps,
        ensure_paused=False,
    )
    unpause_physics(controller)
    return event


def step_and_capture(
    controller,
    writer: cv2.VideoWriter | None,
    action: str,
    *,
    postprocess: Callable[[Any], Any] | None = None,
    **kwargs,
):
    event = controller.step(action=action, **kwargs) if kwargs else controller.step(action=action)
    writer, frames = capture_event_frame(writer, event, postprocess=postprocess)
    return event, writer, frames


def find_moveahead_success_pose(controller) -> tuple[dict[str, float], float] | None:
    """Search reachable poses for one where MoveAhead succeeds."""
    reachable = controller.step(action="GetReachablePositions").metadata.get("actionReturn") or []
    for point in reachable:
        for yaw in (0.0, 90.0, 180.0, 270.0):
            controller.step(
                action="Teleport",
                position=point,
                rotation={"x": 0.0, "y": float(yaw), "z": 0.0},
                horizon=0.0,
                standing=True,
            )
            ok = bool(controller.last_event.metadata.get("lastActionSuccess", False))
            if not ok:
                continue
            move = controller.step(action="MoveAhead")
            if move.metadata.get("lastActionSuccess", False):
                return dict(point), float(yaw)
    return None


def point_ahead(agent_pos: dict[str, float], yaw_deg: float, distance_m: float = 0.35) -> dict[str, float]:
    target_yaw = math.radians(yaw_deg)
    return {
        "x": float(agent_pos["x"]) + math.sin(target_yaw) * distance_m,
        "y": float(agent_pos.get("y", 0.9)),
        "z": float(agent_pos["z"]) + math.cos(target_yaw) * distance_m,
    }


def pickup_objects(controller, object_types: list[str]) -> list[str]:
    """Pick up one object per type using forceAction."""
    picked: list[str] = []
    for object_type in object_types:
        obj = find_object(controller.last_event, object_type=object_type)
        if obj is None:
            continue
        event = controller.step(
            action="PickupObject",
            objectId=obj["objectId"],
            forceAction=True,
        )
        if event.metadata.get("lastActionSuccess", False):
            picked.append(obj["objectId"])
    return picked


def extract_sample_frames(video_path: Path, out_dir: Path, indices: list[int]) -> list[Path]:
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
            path = out_dir / f"frame_{frame_i:04d}.png"
            cv2.imwrite(str(path), frame)
            saved.append(path)
        frame_i += 1
    cap.release()
    return saved
