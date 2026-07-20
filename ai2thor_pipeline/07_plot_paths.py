#!/usr/bin/env python3
"""Plot planned nav paths and optional executed trajectory from nav CSV."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from thor_utils import output_root, repo_root, scene_graph_dir, world_to_grid


def load_executed_trajectory(csv_path: Path) -> tuple[list[float], list[float]]:
    xs, zs = [], []
    if not csv_path.is_file():
        return xs, zs
    with csv_path.open(newline="", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            xs.append(float(row["x"]))
            zs.append(float(row["z"]))
    return xs, zs


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot iTHOR nav paths.")
    parser.add_argument("--scene", default="FloorPlan1")
    parser.add_argument(
        "--nav-csv",
        type=Path,
        default=None,
        help="Executed trajectory CSV (default: output_ai2thor/autonomous_nav_<scene>_nav.csv).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    scene = args.scene
    sg_dir = scene_graph_dir(scene)
    nav_json = sg_dir / "nav_paths.json"
    grid_path = sg_dir / "reachable_grid.npy"
    meta_path = sg_dir / "scene_graph.json"

    if not nav_json.is_file():
        print(f"Missing {nav_json}; run 04_build_nav_paths.py first.")
        sys.exit(1)

    blob = json.loads(nav_json.read_text(encoding="utf-8"))
    grid = np.load(grid_path) if grid_path.is_file() else None
    meta = json.loads(meta_path.read_text())["reachable_grid_meta"] if meta_path.is_file() else None

    csv_path = args.nav_csv or (output_root() / f"autonomous_nav_{scene}_nav.csv")
    exec_x, exec_z = load_executed_trajectory(csv_path)

    fig, ax = plt.subplots(figsize=(10, 10))
    if grid is not None:
        ax.imshow(grid, origin="lower", cmap="Greys", interpolation="nearest", alpha=0.5)

    anchors = blob.get("anchors") or []
    for i, a in enumerate(anchors):
        if meta:
            r, c = world_to_grid(float(a["x"]), float(a["z"]), meta)
            ax.plot(c, r, "o", color="red", markersize=10)
            ax.text(c + 1, r + 1, f"x{i + 1}", color="red", fontsize=9)
        else:
            ax.plot(float(a["x"]), float(a["z"]), "o", color="red", markersize=10)
            ax.text(float(a["x"]), float(a["z"]), f"x{i + 1}", color="red", fontsize=9)

    for entry in blob.get("paths") or []:
        wps = entry.get("waypoints") or []
        if len(wps) < 2:
            continue
        if meta:
            rs, cs = [], []
            for wp in wps:
                r, c = world_to_grid(wp[0], wp[2], meta)
                rs.append(r)
                cs.append(c)
            ax.plot(cs, rs, "-", color="#1f77b4", linewidth=2, alpha=0.7, label="planned")
        else:
            ax.plot([w[0] for w in wps], [w[2] for w in wps], "-", color="#1f77b4", linewidth=2)

    if exec_x:
        if meta:
            rs, cs = [], []
            for x, z in zip(exec_x, exec_z):
                r, c = world_to_grid(x, z, meta)
                rs.append(r)
                cs.append(c)
            ax.plot(cs, rs, "-", color="#2ca02c", linewidth=1, alpha=0.8, label="executed")
        else:
            ax.plot(exec_x, exec_z, "-", color="#2ca02c", linewidth=1, alpha=0.8, label="executed")

    ax.set_title(f"{scene} — planned vs executed")
    ax.set_aspect("equal")
    if exec_x:
        ax.legend(loc="upper right")
    fig.tight_layout()

    out_path = args.out or (output_root() / f"{scene}_marked_path.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
