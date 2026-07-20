#!/usr/bin/env python3
"""Stage 2: build object/receptacle scene graphs + reachability maps from iTHOR metadata."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from thor_utils import (
    get_reachable_positions,
    load_scene_list,
    make_controller,
    output_root,
    rasterize_reachable,
    repo_root,
    scene_graph_dir,
)


def build_object_graph(objects: list[dict]) -> tuple[nx.DiGraph, list[dict]]:
    """Build directed graph: receptacle -> contained object."""
    G = nx.DiGraph()
    nodes: list[dict] = []
    id_to_obj: dict[str, dict] = {}
    for obj in objects:
        oid = obj.get("objectId", "")
        id_to_obj[oid] = obj
        pos = obj.get("position") or {}
        entry = {
            "objectId": oid,
            "objectType": obj.get("objectType", ""),
            "name": obj.get("name", ""),
            "position": [pos.get("x"), pos.get("y"), pos.get("z")],
            "pickupable": bool(obj.get("pickupable", False)),
            "openable": bool(obj.get("openable", False)),
            "isOpen": bool(obj.get("isOpen", False)),
            "receptacle": bool(obj.get("receptacle", False)),
        }
        nodes.append(entry)
        G.add_node(oid, **entry)

    for obj in objects:
        oid = obj.get("objectId", "")
        for parent in obj.get("parentReceptacles") or []:
            if parent in id_to_obj:
                G.add_edge(parent, oid, relation="inside")
        for child in obj.get("receptacleObjectIds") or []:
            if child in id_to_obj:
                G.add_edge(oid, child, relation="contains")

    return G, nodes


def draw_scene_graph(G: nx.DiGraph, out_path: Path, title: str) -> None:
    if G.number_of_nodes() == 0:
        return
    # Limit layout to receptacle nodes + their direct children for readability
    receptacles = [n for n, d in G.nodes(data=True) if d.get("receptacle")]
    if not receptacles:
        sub = G
    else:
        keep = set(receptacles)
        for r in receptacles:
            keep.update(G.successors(r))
        sub = G.subgraph(keep).copy()
    if sub.number_of_nodes() > 80:
        sub = G.subgraph(list(G.nodes())[:80]).copy()

    pos = {}
    for i, n in enumerate(sub.nodes()):
        d = sub.nodes[n]
        p = d.get("position") or [0, 0, 0]
        pos[n] = (float(p[0]), float(p[2]))

    fig, ax = plt.subplots(figsize=(10, 8))
    nx.draw_networkx_nodes(sub, pos, node_size=120, node_color="#4C72B0", ax=ax)
    nx.draw_networkx_edges(sub, pos, arrows=True, arrowsize=8, ax=ax, alpha=0.5)
    labels = {
        n: (sub.nodes[n].get("objectType") or n)[:20]
        for n in sub.nodes()
    }
    nx.draw_networkx_labels(sub, pos, labels=labels, font_size=5, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def draw_reachable_map(grid: np.ndarray, meta: dict, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(grid, origin="lower", cmap="Greys", interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("x cell")
    ax.set_ylabel("z cell")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def process_scene(scene: str, headless: bool) -> bool:
    controller = None
    try:
        controller = make_controller(scene, headless=headless, render_depth=False)
        ev = controller.step(action="Pass")
        objects = ev.metadata.get("objects") or []
        reachable = get_reachable_positions(controller)

        G, nodes = build_object_graph(objects)
        grid, grid_meta = rasterize_reachable(reachable)

        out_dir = scene_graph_dir(scene)
        out_dir.mkdir(parents=True, exist_ok=True)

        graph_blob = {
            "scene": scene,
            "platform": "ai2thor_ithor",
            "num_objects": len(objects),
            "num_reachable": len(reachable),
            "nodes": nodes,
            "edges": [
                {"source": u, "target": v, **d}
                for u, v, d in G.edges(data=True)
            ],
            "reachable_grid_meta": grid_meta,
        }
        (out_dir / "scene_graph.json").write_text(
            json.dumps(graph_blob, indent=2), encoding="utf-8"
        )
        np.save(out_dir / "reachable_grid.npy", grid)

        draw_scene_graph(G, out_dir / "scene_graph.png", f"{scene} object graph")
        draw_reachable_map(grid, grid_meta, out_dir / "reachable_map.png", f"{scene} reachable")

        print(
            f"  {scene}: {len(objects)} objects, {len(reachable)} reachable, "
            f"{G.number_of_edges()} edges -> {out_dir}"
        )
        return True
    except Exception as e:
        print(f"  FAIL {scene}: {e}")
        return False
    finally:
        if controller is not None:
            controller.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build iTHOR scene graphs.")
    parser.add_argument(
        "--scenes-file",
        type=Path,
        default=repo_root() / "ai2thor_pipeline" / "selected_scenes.txt",
    )
    parser.add_argument("--scenes", nargs="*", help="Override scene list.")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=output_root() / "scene_graphs",
    )
    args = parser.parse_args()

    scenes = args.scenes if args.scenes else load_scene_list(args.scenes_file)
    ok = sum(process_scene(s, args.headless) for s in scenes)
    print(f"\nDone: {ok}/{len(scenes)} scene graphs.")
    sys.exit(0 if ok == len(scenes) else 1)


if __name__ == "__main__":
    main()
