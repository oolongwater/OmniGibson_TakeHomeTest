#!/usr/bin/env python3
"""
Stage 4: autonomous navigation on iTHOR using native GetShortestPathToPoint + discrete stepping.

Records FPV video from event.frame (offscreen render per step, not screen capture).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, TextIO

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from thor_utils import (
    GOAL_REACH_M,
    GRID_SIZE,
    ROTATE_STEP_DEG,
    agent_pose,
    distance_xz,
    get_reachable_positions,
    get_shortest_path,
    make_controller,
    output_root,
    repo_root,
    scene_graph_dir,
    snap_to_reachable,
    teleport,
    wrap_angle_deg,
    yaw_toward,
)
from video_utils import finalize_mp4, probe_video, rgb_to_bgr_uint8

MAX_STEPS_DEFAULT = 4000
SHORT_STEPS = 500
STUCK_WINDOW = 160
STUCK_PROGRESS_M = 0.06
MAX_STUCK_EPISODES = 6
MAX_STEPS_PER_GOAL = 1200
CSV_FLUSH_EVERY = 30


@dataclass
class RunDiagnostics:
    replan_count: int = 0
    path_fail_count: int = 0
    failed_actions: int = 0
    events_fp: Optional[TextIO] = None

    def log_event(self, kind: str, **fields: Any) -> None:
        if self.events_fp is None:
            return
        self.events_fp.write(json.dumps({"kind": kind, **fields}, default=str) + "\n")
        self.events_fp.flush()


def load_tour_anchors(scene: str) -> list[tuple[float, float, float, str]]:
    nav_path = scene_graph_dir(scene) / "nav_paths.json"
    if not nav_path.is_file():
        raise FileNotFoundError(
            f"Missing {nav_path}; run 04_build_nav_paths.py --scenes {scene} first."
        )
    blob = json.loads(nav_path.read_text(encoding="utf-8"))
    return [
        (float(a["x"]), float(a["y"]), float(a["z"]), str(a.get("label", "anchor")))
        for a in blob.get("anchors") or []
    ]


def pick_nav_target(
    path: list[dict],
    ax: float,
    az: float,
    goal_x: float,
    goal_z: float,
) -> tuple[float, float]:
    if not path:
        return goal_x, goal_z
    for i in range(1, len(path)):
        px, pz = float(path[i]["x"]), float(path[i]["z"])
        if distance_xz(ax, az, px, pz) > GRID_SIZE * 0.55:
            return px, pz
    return goal_x, goal_z


def nav_step(controller, tx: float, tz: float, *, fail_streak: int = 0) -> tuple[Any, str, bool]:
    event = controller.last_event
    ax, az, yaw = agent_pose(event)
    target_yaw = yaw_toward(ax, az, tx, tz)
    err = wrap_angle_deg(target_yaw - yaw)
    if fail_streak >= 2:
        event = controller.step(action="MoveBack")
        event = controller.step(action="RotateRight")
        return event, "MoveBack+Rotate", True
    if abs(err) > ROTATE_STEP_DEG * 0.55:
        action = "RotateRight" if err > 0 else "RotateLeft"
        event = controller.step(action=action)
        return event, action, True
    event = controller.step(action="MoveAhead")
    ok = bool(event.metadata.get("lastActionSuccess", True))
    return event, "MoveAhead", ok


def navigate_to_goal(
    controller,
    goal_x: float,
    goal_y: float,
    goal_z: float,
    *,
    max_steps: int,
    record: bool,
    video_path: Path,
    writer: cv2.VideoWriter | None,
    csv_writer,
    diag: RunDiagnostics,
    goal_idx: int,
    goal_label: str,
    step_offset: int,
) -> tuple[Any, cv2.VideoWriter | None, int, bool, float]:
    """Navigate until goal reached or budget exhausted. Returns (event, writer, steps_used, reached, path_m)."""
    event = controller.last_event
    current_path: list[dict] | None = None
    current_geo: float | None = None
    dist_hist: deque[float] = deque(maxlen=STUCK_WINDOW)
    stuck_episodes = 0
    path_m = 0.0
    prev_x, prev_z = agent_pose(event)[0], agent_pose(event)[1]
    reached = False

    fail_streak = 0
    last_pos = (prev_x, prev_z)
    pos_stall = 0

    for local in range(max_steps):
        step = step_offset + local
        ax, az, yaw = agent_pose(event)
        dist_goal = distance_xz(ax, az, goal_x, goal_z)

        if dist_goal < GOAL_REACH_M:
            reached = True
            break

        if current_path is None:
            path, geo = get_shortest_path(controller, goal_x, goal_z, y=goal_y)
            diag.replan_count += 1
            if path is None:
                diag.path_fail_count += 1
                current_path = None
                current_geo = None
            else:
                current_path = path
                current_geo = geo

        if current_path is not None:
            tx, tz = pick_nav_target(current_path, ax, az, goal_x, goal_z)
            event, action_name, action_ok = nav_step(controller, tx, tz, fail_streak=fail_streak)
            if not action_ok:
                diag.failed_actions += 1
                fail_streak += 1
                current_path = None
            else:
                if action_name == "MoveAhead":
                    fail_streak = 0
        else:
            event, action_name, action_ok = nav_step(controller, goal_x, goal_z, fail_streak=fail_streak)
            if not action_ok:
                diag.failed_actions += 1
                fail_streak += 1
            else:
                if action_name == "MoveAhead":
                    fail_streak = 0

        ax, az, yaw = agent_pose(event)
        dist_goal = distance_xz(ax, az, goal_x, goal_z)
        path_m += distance_xz(prev_x, prev_z, ax, az)
        if distance_xz(last_pos[0], last_pos[1], ax, az) < 0.02:
            pos_stall += 1
        else:
            pos_stall = 0
        last_pos = (ax, az)
        prev_x, prev_z = ax, az
        dist_hist.append(dist_goal)

        if record and event.frame is not None:
            bgr = rgb_to_bgr_uint8(event.frame)
            if writer is None:
                hh, ww = bgr.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(video_path),
                    fourcc,
                    10.0,
                    (ww, hh),
                )
            writer.write(bgr)

        csv_writer.writerow(
            [
                step, f"{ax:.4f}", f"{az:.4f}", f"{yaw:.4f}",
                goal_idx, goal_label, f"{goal_x:.4f}", f"{goal_z:.4f}",
                f"{dist_goal:.4f}", action_name, int(action_ok),
                len(current_path) if current_path else 0,
                f"{current_geo:.4f}" if current_geo is not None else "",
                diag.replan_count,
            ]
        )

        if pos_stall >= 12:
            event = controller.step(action="MoveBack")
            event = controller.step(action="MoveBack")
            for _ in range(6):
                event = controller.step(action="RotateRight")
            current_path = None
            fail_streak = 0
            pos_stall = 0

        if (
            len(dist_hist) >= STUCK_WINDOW
            and dist_hist[0] - dist_hist[-1] < STUCK_PROGRESS_M
        ):
            stuck_episodes += 1
            dist_hist.clear()
            for _ in range(4):
                event = controller.step(action="RotateRight")
            current_path = None
            if stuck_episodes >= MAX_STUCK_EPISODES:
                break

        if local % 100 == 0:
            print(f"  [goal {goal_label}] step={local} dist={dist_goal:.2f}m")

    return event, writer, local + 1, reached, path_m


def main() -> None:
    parser = argparse.ArgumentParser(description="iTHOR autonomous nav + optional FPV record.")
    parser.add_argument("--scene", default="FloorPlan1")
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=output_root())
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    scene = args.scene
    n_steps_max = args.max_steps or (SHORT_STEPS if args.short else MAX_STEPS_DEFAULT)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"autonomous_nav_{scene}"
    video_path = out_dir / f"{prefix}_fpv.mp4"
    csv_path = out_dir / f"{prefix}_nav.csv"
    events_path = out_dir / f"{prefix}_events.log"
    summary_path = out_dir / f"{prefix}_summary.json"

    anchors = load_tour_anchors(scene)
    if len(anchors) < 2:
        print("Need at least 2 tour anchors.")
        sys.exit(1)

    controller = None
    writer: cv2.VideoWriter | None = None
    events_fp = open(events_path, "w", encoding="utf-8")
    csv_fp = open(csv_path, "w", newline="", encoding="utf-8")
    diag = RunDiagnostics(events_fp=events_fp)

    goals_reached = 0
    goals_skipped = 0
    total_path_m = 0.0
    global_step = 0
    per_goal_stats: list[dict] = []

    try:
        controller = make_controller(scene, headless=args.headless, render_depth=False)
        reachable = get_reachable_positions(controller)

        sx, sy, sz, start_label = anchors[0]
        snap = snap_to_reachable(sx, sz, reachable, max_dist=2.0)
        if snap:
            sx, sy, sz = snap
        teleport(controller, sx, sy, sz, yaw=0.0)
        event = controller.last_event
        diag.log_event("spawn", x=sx, y=sy, z=sz, scene=scene, label=start_label)
        print(f"[SPAWN] {start_label} at ({sx:.2f},{sz:.2f})")

        csv_writer = csv.writer(csv_fp)
        csv_writer.writerow(
            [
                "step", "x", "z", "yaw", "goal_idx", "goal_label",
                "goal_x", "goal_z", "dist_to_goal", "action", "action_success",
                "path_len_pts", "geodesic_m", "replan_count",
            ]
        )

        tour_goals = list(enumerate(anchors[1:], start=1))
        for goal_idx, (goal_x, goal_y, goal_z, goal_label) in tour_goals:
            if global_step >= n_steps_max:
                break
            budget = min(MAX_STEPS_PER_GOAL, n_steps_max - global_step)
            diag.log_event(
                "goal_selected", goal_idx=goal_idx, label=goal_label,
                x=goal_x, y=goal_y, z=goal_z,
            )
            print(f"[GOAL] {goal_label} target=({goal_x:.2f},{goal_z:.2f}) budget={budget}")

            event, writer, used, reached, seg_m = navigate_to_goal(
                controller,
                goal_x,
                goal_y,
                goal_z,
                max_steps=budget,
                record=args.record,
                video_path=video_path,
                writer=writer if args.record else None,
                csv_writer=csv_writer,
                diag=diag,
                goal_idx=goal_idx,
                goal_label=goal_label,
                step_offset=global_step,
            )
            global_step += used
            total_path_m += seg_m

            if reached:
                goals_reached += 1
                print(f"*** Reached {goal_label} (used {used} steps) ***")
                per_goal_stats.append({"goal_idx": goal_idx, "label": goal_label, "status": "reached"})
                diag.log_event("goal_reached", goal_idx=goal_idx, label=goal_label, steps=used)
            else:
                goals_skipped += 1
                print(f"[SKIP] {goal_label} after {used} steps")
                per_goal_stats.append({"goal_idx": goal_idx, "label": goal_label, "status": "skipped"})
                diag.log_event("goal_skipped", goal_idx=goal_idx, label=goal_label, steps=used)

            if global_step % CSV_FLUSH_EVERY == 0:
                csv_fp.flush()

        diag.log_event(
            "run_complete",
            steps=global_step,
            goals_reached=goals_reached,
            goals_skipped=goals_skipped,
        )

    finally:
        events_fp.close()
        csv_fp.close()
        if writer is not None:
            writer.release()
        if controller is not None:
            controller.stop()

    video_info: dict = {}
    if args.record and video_path.is_file():
        finalize_mp4(video_path)
        video_info = probe_video(video_path)

    num_tour_goals = len(anchors) - 1
    summary = {
        "scene": scene,
        "steps": global_step,
        "num_anchors": len(anchors),
        "num_tour_goals": num_tour_goals,
        "goals_reached": goals_reached,
        "goals_skipped": goals_skipped,
        "total_path_m": total_path_m,
        "replan_count": diag.replan_count,
        "path_fail_count": diag.path_fail_count,
        "failed_actions": diag.failed_actions,
        "per_goal": per_goal_stats,
        "video": video_info,
        "success": goals_reached >= num_tour_goals and goals_skipped == 0,
        "artifacts": {
            "video_mp4": str(video_path.relative_to(repo_root())) if video_path.is_file() else None,
            "nav_csv": str(csv_path.relative_to(repo_root())),
            "events": str(events_path.relative_to(repo_root())),
            "summary_json": str(summary_path.relative_to(repo_root())),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 72)
    print("SUMMARY")
    print(f"  Scene: {scene}")
    print(f"  Steps: {summary['steps']}")
    print(f"  Goals reached: {goals_reached} / {num_tour_goals}")
    print(f"  Goals skipped: {goals_skipped}")
    print(f"  Path length: {total_path_m:.2f} m")
    if args.record:
        print(f"  Video: {video_path} {video_info}")
    print(f"  Success: {summary['success']}")
    print("=" * 72)

    if args.once and not summary["success"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
