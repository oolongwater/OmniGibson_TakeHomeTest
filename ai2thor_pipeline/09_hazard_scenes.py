#!/usr/bin/env python3
"""
Parameterized hazard scenes for AI2-THOR (proposal section 3.1.1).

Runs one of three hazard families (smoke / earthquake / obstruction) as a
causally evolving scene driven by latent variables, and renders an MP4 that
composites the agent first-person view with an overhead map view.

Each hazard exposes latent variables (severity, onset, spread/growth, seed)
and a transparent per-tick propagation rule (see hazard_model.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hazard_model import HazardConfig, build_hazard
from hazard_utils import (
    advance_physics,
    apply_fog_overlay,
    extract_sample_frames,
    hazard_artifact_paths,
    pause_physics,
    unpause_physics,
)
from thor_utils import make_controller, output_root
from video_utils import finalize_mp4, probe_video, rgb_to_bgr_uint8

CAPTURE_SUBSTEPS = 3
LABEL_COLOR = (255, 255, 255)
LABEL_BG = (0, 0, 0)

# Per-scene capture profiles: (fps, substeps_per_tick, hold_paused, time_step).
# earthquake renders every physics step at 30 fps for smooth, non-teleporting
# motion; smoke/obstruction keep the lighter 10 fps profile.
SCENE_CAPTURE_PROFILES = {
    "earthquake": {"fps": 30, "substeps": 8, "hold_paused": True, "time_step": 1.0 / 30.0},
    "smoke": {"fps": 10, "substeps": CAPTURE_SUBSTEPS, "hold_paused": False, "time_step": 0.05},
    "obstruction": {"fps": 10, "substeps": CAPTURE_SUBSTEPS, "hold_paused": False, "time_step": 0.05},
}


def capture_profile(name: str, fps_override: int | None) -> dict[str, Any]:
    profile = dict(SCENE_CAPTURE_PROFILES.get(name, SCENE_CAPTURE_PROFILES["smoke"]))
    if fps_override is not None:
        profile["fps"] = fps_override
    return profile


def _shift_fpv(fpv_bgr: np.ndarray, shift: tuple[int, int]) -> np.ndarray:
    """Image-space camera shake: translate the FPV half, edge-replicate borders."""
    dx, dy = int(shift[0]), int(shift[1])
    if dx == 0 and dy == 0:
        return fpv_bgr
    h, w = fpv_bgr.shape[:2]
    mat = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(fpv_bgr, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)


def add_overhead_camera(controller) -> bool:
    props_event = controller.step(action="GetMapViewCameraProperties")
    props = props_event.metadata.get("actionReturn")
    if not props or not props_event.metadata.get("lastActionSuccess", False):
        return False
    event = controller.step(
        action="AddThirdPartyCamera",
        position=props["position"],
        rotation=props["rotation"],
        orthographic=props.get("orthographic", True),
        orthographicSize=props.get("orthographicSize", 3.0),
    )
    return bool(event.metadata.get("lastActionSuccess", False))


def _label_lines(name: str, step: int, report: dict[str, Any]) -> list[str]:
    lines = [f"{name.upper()}  step {step}"]
    if name == "smoke":
        lines.append(f"visibility={report.get('visibility')}  density={report.get('agent_density')}")
        lines.append(f"broken={report.get('num_broken_total')}  access_lost={report.get('access_invalidated')}")
    elif name == "earthquake":
        lines.append(f"pushed={report.get('num_pushed')}  moving={report.get('num_moving')}")
        lines.append(f"broken={report.get('num_broken_total')}  impulse={report.get('impulse_newtons')}N")
    elif name == "obstruction":
        lines.append(f"edge={report.get('edge_state')}  placed={report.get('placed_count')}")
        lines.append(f"path_cost={report.get('path_cost')}  move_ok={report.get('moveahead_ok')}")
    return lines


def _draw_labels(bgr: np.ndarray, lines: list[str]) -> np.ndarray:
    y = 22
    for line in lines:
        (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(bgr, (6, y - th - 4), (10 + tw, y + 4), LABEL_BG, -1)
        cv2.putText(bgr, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, LABEL_COLOR, 1, cv2.LINE_AA)
        y += th + 10
    return bgr


def _compose_frame(
    event, density: float, lines: list[str], fpv_shift: tuple[int, int] = (0, 0)
) -> np.ndarray | None:
    if event.frame is None:
        return None
    fpv_rgb = apply_fog_overlay(event.frame, density) if density > 0 else event.frame
    fpv_bgr = rgb_to_bgr_uint8(fpv_rgb)
    if fpv_shift != (0, 0):
        fpv_bgr = _shift_fpv(fpv_bgr, fpv_shift)
    h = fpv_bgr.shape[0]

    tpf = getattr(event, "third_party_camera_frames", None)
    if tpf:
        over_bgr = rgb_to_bgr_uint8(tpf[0])
        scale = h / over_bgr.shape[0]
        over_bgr = cv2.resize(over_bgr, (int(over_bgr.shape[1] * scale), h))
        divider = np.full((h, 4, 3), (60, 60, 60), dtype=np.uint8)
        combined = np.hstack([fpv_bgr, divider, over_bgr])
    else:
        combined = fpv_bgr
    return _draw_labels(combined, lines)


def run_scene(
    controller,
    name: str,
    config: HazardConfig,
    *,
    physics_steps_final: int = 0,
    fps_override: int | None = None,
) -> dict[str, Any]:
    paths = hazard_artifact_paths(config.scene, f"scene_{name}")
    video_path = paths["video"]
    video_path.parent.mkdir(parents=True, exist_ok=True)

    profile = capture_profile(name, fps_override)
    fps = int(profile["fps"])
    substeps = int(profile["substeps"])
    hold_paused = bool(profile["hold_paused"])
    time_step = float(profile["time_step"])

    controller.reset(config.scene)
    has_overhead = add_overhead_camera(controller)

    hazard = build_hazard(name, config)
    setup_info = hazard.setup(controller)

    writer: cv2.VideoWriter | None = None
    frames_written = 0
    trace: list[dict[str, Any]] = []

    # For the earthquake regime we pause physics once and never unpause between
    # ticks, so no simulation time passes un-rendered (no teleporting objects).
    if hold_paused:
        pause_physics(controller)

    for step in range(hazard.total_steps()):
        report = hazard.tick(controller, step)
        trace.append(report)
        density = float(getattr(hazard, "render_density", 0.0))
        shift = tuple(getattr(hazard, "render_shift", (0, 0)))
        lines = _label_lines(name, step, report)

        if not hold_paused:
            pause_physics(controller)
        for _ in range(substeps):
            event = advance_physics(controller, time_step)
            frame = _compose_frame(event, density, lines, fpv_shift=shift)
            if frame is None:
                continue
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h))
            writer.write(frame)
            frames_written += 1
        if not hold_paused:
            unpause_physics(controller)

    final_info = hazard.finalize(controller)

    # a short settling tail so the final state is visible
    density = float(getattr(hazard, "render_density", 0.0))
    tail_lines = _label_lines(name, hazard.total_steps() - 1, trace[-1] if trace else {})
    for _ in range(max(0, physics_steps_final)):
        event = controller.step(action="Pass")
        frame = _compose_frame(event, density, tail_lines)
        if frame is not None and writer is not None:
            writer.write(frame)
            frames_written += 1

    if writer is not None:
        writer.release()

    if not video_path.is_file() or frames_written <= 0:
        raise RuntimeError(f"No frames written for {name} scene at {video_path}")

    finalize_mp4(video_path)
    probe = probe_video(video_path)
    sample_idx = [max(0, int(frames_written * frac) - 1) for frac in (0.25, 0.5, 0.75)]
    samples = extract_sample_frames(video_path, paths["frames_dir"], sample_idx)

    summary = {
        "hazard": name,
        "scene": config.scene,
        "config": config.to_dict(),
        "has_overhead_camera": has_overhead,
        "setup": setup_info,
        "final": final_info,
        "capture_profile": {
            "fps": fps,
            "substeps_per_tick": substeps,
            "hold_paused": hold_paused,
            "time_step": time_step,
        },
        "num_ticks": len(trace),
        "trace_sample": trace[:: max(1, len(trace) // 10)],
        "trace_full": trace,
        "frames_written": frames_written,
        "video": probe,
        "sample_frames": [str(p.relative_to(output_root().parent)) for p in samples],
        "output_mp4": str(video_path.relative_to(output_root().parent)),
    }
    paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    print("=" * 64)
    print(f"HAZARD SCENE: {summary['hazard']} | scene: {summary['scene']}")
    print(f"  Video:  {summary['output_mp4']}")
    print(f"  Frames: {summary['frames_written']}  Probe: {summary['video']}")
    final = summary.get("final", {})
    for key in (
        "passage_blocked", "final_edge_state", "objects_placed",
        "broken_object_ids", "num_state_changes",
        "reachable_before", "reachable_after",
    ):
        if key in final:
            print(f"  {key}: {final[key]}")
    print("=" * 64)


def build_config(name: str, args) -> HazardConfig:
    return HazardConfig(
        hazard_type=name,
        scene=args.scene,
        severity=args.severity,
        seed=args.seed,
        onset_step=args.onset,
        total_ticks=args.ticks,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parameterized hazard scenes (proposal 3.1.1) with MP4 per family."
    )
    parser.add_argument("hazard", choices=["smoke", "earthquake", "obstruction", "all"])
    parser.add_argument("--scene", default="FloorPlan1")
    parser.add_argument("--severity", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--onset", type=int, default=3)
    parser.add_argument("--ticks", type=int, default=40)
    parser.add_argument(
        "--fps", type=int, default=None,
        help="Override writer FPS for all scenes (default: per-scene profile; "
             "earthquake=30, smoke/obstruction=10).",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    names = ["smoke", "earthquake", "obstruction"] if args.hazard == "all" else [args.hazard]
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
        for name in names:
            print(f"\nRunning {name} hazard scene on {args.scene} "
                  f"(severity={args.severity}, seed={args.seed})...")
            config = build_config(name, args)
            summary = run_scene(
                controller, name, config,
                physics_steps_final=8, fps_override=args.fps,
            )
            summaries.append(summary)
            print_summary(summary)
    finally:
        if controller is not None:
            controller.stop()

    failed = [
        s for s in summaries
        if (s.get("video") or {}).get("frame_count", 0) <= 0
        or (s.get("video") or {}).get("duration", 0) <= 0
    ]
    if failed:
        print("FAIL: one or more hazard scenes produced empty videos.")
        sys.exit(1)


if __name__ == "__main__":
    main()
