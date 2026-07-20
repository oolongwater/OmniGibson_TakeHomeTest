#!/usr/bin/env python3
"""Stage 5: render RGB + depth stills at sampled reachable poses."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from thor_utils import (
    farthest_point_sample,
    get_reachable_positions,
    load_scene_list,
    make_controller,
    output_root,
    repo_root,
    teleport,
    yaw_toward,
)
from video_utils import rgb_to_bgr_uint8


def process_scene(scene: str, num_views: int, headless: bool, out_root: Path) -> bool:
    controller = None
    try:
        controller = make_controller(scene, headless=headless, render_depth=True)
        reachable = get_reachable_positions(controller)
        if not reachable:
            print(f"  FAIL {scene}: no reachable positions")
            return False

        tuples = [(float(p["x"]), float(p["y"]), float(p["z"])) for p in reachable]
        samples = farthest_point_sample(tuples, min(num_views, len(tuples)))

        out_dir = out_root / scene
        out_dir.mkdir(parents=True, exist_ok=True)
        meta_list = []

        for i, (x, y, z) in enumerate(samples):
            # Face toward room center (mean position)
            cx = sum(t[0] for t in tuples) / len(tuples)
            cz = sum(t[2] for t in tuples) / len(tuples)
            yaw = yaw_toward(x, z, cx, cz)
            ev = teleport(controller, x, y, z, yaw=yaw)
            ev = controller.step(action="Pass")

            rgb_path = out_dir / f"view_{i:03d}_rgb.png"
            depth_path = out_dir / f"view_{i:03d}_depth.png"

            if ev.frame is not None:
                bgr = rgb_to_bgr_uint8(ev.frame)
                cv2.imwrite(str(rgb_path), bgr)

            if ev.depth_frame is not None:
                depth = np.asarray(ev.depth_frame, dtype=np.float32)
                depth_norm = np.clip(depth / max(depth.max(), 1e-6), 0, 1)
                depth_u8 = (depth_norm * 255).astype(np.uint8)
                cv2.imwrite(str(depth_path), depth_u8)

            meta_list.append(
                {
                    "index": i,
                    "x": x,
                    "y": y,
                    "z": z,
                    "yaw": yaw,
                    "rgb": rgb_path.name,
                    "depth": depth_path.name,
                }
            )

        (out_dir / "views_meta.json").write_text(
            json.dumps({"scene": scene, "views": meta_list}, indent=2),
            encoding="utf-8",
        )
        print(f"  {scene}: {len(samples)} views -> {out_dir}")
        return True
    except Exception as e:
        print(f"  FAIL {scene}: {e}")
        return False
    finally:
        if controller is not None:
            controller.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Render iTHOR robot views.")
    parser.add_argument(
        "--scenes-file",
        type=Path,
        default=repo_root() / "ai2thor_pipeline" / "selected_scenes.txt",
    )
    parser.add_argument("--scenes", nargs="*", help="Override scene list.")
    parser.add_argument("--scene", help="Single scene shorthand.")
    parser.add_argument("--num-views", type=int, default=8)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=output_root() / "robot_views",
    )
    args = parser.parse_args()

    if args.scene:
        scenes = [args.scene]
    elif args.scenes:
        scenes = args.scenes
    else:
        scenes = load_scene_list(args.scenes_file)

    random.seed(42)
    ok = sum(process_scene(s, args.num_views, args.headless, args.output_dir) for s in scenes)
    print(f"\nDone: {ok}/{len(scenes)} scenes rendered.")
    sys.exit(0 if ok == len(scenes) else 1)


if __name__ == "__main__":
    main()
