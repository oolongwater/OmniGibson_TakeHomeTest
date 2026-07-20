#!/usr/bin/env python3
"""Stage 3: build anchor tour paths via GetShortestPathToPoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from thor_utils import (
    CURATED_ITHOR_SCENES,
    distance_xz,
    farthest_point_sample,
    get_reachable_positions,
    get_shortest_path,
    load_scene_list,
    make_controller,
    output_root,
    rasterize_reachable,
    repo_root,
    scene_graph_dir,
    snap_anchors_to_reachable,
    snap_to_reachable,
    teleport,
    world_to_grid,
)

NUM_TOUR_ANCHORS = 7


def pick_anchors(reachable: list[dict], num_anchors: int = NUM_TOUR_ANCHORS) -> list[dict]:
    """Farthest-point sample tour anchors from reachable positions."""
    tuples = [(float(p["x"]), float(p["y"]), float(p["z"])) for p in reachable]
    if len(tuples) <= num_anchors:
        return [{"x": t[0], "y": t[1], "z": t[2]} for t in tuples]
    sampled = farthest_point_sample(tuples, num_anchors, seed_idx=0)
    return [{"x": t[0], "y": t[1], "z": t[2]} for t in sampled]


def build_tour_paths(controller, anchors: list[dict]) -> list[dict]:
    """Build consecutive anchor-to-anchor paths (closed tour back to first)."""
    paths: list[dict] = []
    if len(anchors) < 2:
        return paths
    n = len(anchors)
    for i in range(n):
        a = anchors[i]
        b = anchors[(i + 1) % n]
        label_a = f"anchor_{i + 1}"
        label_b = f"anchor_{(i + 1) % n + 1}"
        if i == n - 1:
            label_b = "anchor_1"

        snap = snap_to_reachable(float(a["x"]), float(a["z"]), get_reachable_positions(controller))
        if snap:
            teleport(controller, snap[0], snap[1], snap[2], yaw=0.0)

        path, dist = get_shortest_path(controller, float(b["x"]), float(b["z"]), y=float(b["y"]))
        waypoints = []
        if path:
            waypoints = [[float(p["x"]), float(p["y"]), float(p["z"])] for p in path]
        paths.append(
            {
                "from_label": label_a,
                "to_label": label_b,
                "from_xy": [float(a["x"]), float(a["z"])],
                "to_xy": [float(b["x"]), float(b["z"])],
                "ok": path is not None,
                "geodesic_m": dist,
                "waypoints": waypoints,
            }
        )
    return paths


def draw_overlay(
    scene: str,
    grid: np.ndarray,
    grid_meta: dict,
    anchors: list[dict],
    paths: list[dict],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(grid, origin="lower", cmap="Greys", interpolation="nearest", alpha=0.6)

    for i, a in enumerate(anchors):
        r, c = world_to_grid(float(a["x"]), float(a["z"]), grid_meta)
        ax.plot(c, r, "o", color="red", markersize=8)
        ax.text(c + 1, r + 1, f"x{i + 1}", color="red", fontsize=8)

    for entry in paths:
        wps = entry.get("waypoints") or []
        if len(wps) < 2:
            continue
        rs, cs = [], []
        for wp in wps:
            r, c = world_to_grid(wp[0], wp[2], grid_meta)
            rs.append(r)
            cs.append(c)
        ax.plot(cs, rs, "-", color="#1f77b4", linewidth=1.5, alpha=0.8)

    ax.set_title(f"{scene} nav paths (anchor tour)")
    ax.set_xlabel("x cell")
    ax.set_ylabel("z cell")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def process_scene(scene: str, headless: bool) -> bool:
    controller = None
    try:
        sg_dir = scene_graph_dir(scene)
        grid_path = sg_dir / "reachable_grid.npy"
        meta_path = sg_dir / "scene_graph.json"

        controller = make_controller(scene, headless=headless, render_depth=False)
        reachable = get_reachable_positions(controller)
        if not reachable:
            print(f"  FAIL {scene}: no reachable positions")
            return False

        anchors_raw = pick_anchors(reachable, NUM_TOUR_ANCHORS)
        anchor_dicts = snap_anchors_to_reachable(
            [{"label": f"anchor_{i+1}", **a} for i, a in enumerate(anchors_raw)],
            reachable,
        )
        anchors = [{"x": a["x"], "y": a["y"], "z": a["z"]} for a in anchor_dicts]
        paths = build_tour_paths(controller, anchors)

        room_type = dict(CURATED_ITHOR_SCENES).get(scene, "unknown")
        blob = {
            "scene": scene,
            "room_type": room_type,
            "num_anchors": len(anchors),
            "anchors": [
                {
                    "label": a.get("label", f"anchor_{i + 1}"),
                    "x": a["x"],
                    "y": a["y"],
                    "z": a["z"],
                    "room": room_type,
                    "snapped": a.get("snapped", False),
                }
                for i, a in enumerate(anchor_dicts)
            ],
            "paths": paths,
        }
        sg_dir.mkdir(parents=True, exist_ok=True)
        (sg_dir / "nav_paths.json").write_text(json.dumps(blob, indent=2), encoding="utf-8")

        if grid_path.is_file() and meta_path.is_file():
            grid = np.load(grid_path)
            meta = json.loads(meta_path.read_text())["reachable_grid_meta"]
        else:
            grid, meta = rasterize_reachable(reachable)

        draw_overlay(scene, grid, meta, anchors, paths, sg_dir / "nav_paths_overlay.png")

        ok_paths = sum(1 for p in paths if p.get("ok"))
        print(f"  {scene}: {len(anchors)} anchors, {ok_paths}/{len(paths)} path segments OK")
        return ok_paths == len(paths) if paths else len(anchors) >= 1
    except Exception as e:
        print(f"  FAIL {scene}: {e}")
        import traceback

        traceback.print_exc()
        return False
    finally:
        if controller is not None:
            controller.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build iTHOR nav paths.")
    parser.add_argument(
        "--scenes-file",
        type=Path,
        default=repo_root() / "ai2thor_pipeline" / "selected_scenes.txt",
    )
    parser.add_argument("--scenes", nargs="*", help="Override scene list.")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    scenes = args.scenes if args.scenes else load_scene_list(args.scenes_file)
    ok = sum(process_scene(s, args.headless) for s in scenes)
    print(f"\nDone: {ok}/{len(scenes)} nav path sets.")
    sys.exit(0 if ok == len(scenes) else 1)


if __name__ == "__main__":
    main()
