#!/usr/bin/env python3
"""Stage 1a: emit curated iTHOR scene list to selected_scenes.txt."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from thor_utils import CURATED_ITHOR_SCENES, repo_root, write_scene_list


def main() -> None:
    parser = argparse.ArgumentParser(description="Write curated iTHOR scene list.")
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root() / "ai2thor_pipeline" / "selected_scenes.txt",
        help="Output scene list path.",
    )
    args = parser.parse_args()
    scenes = [s for s, _ in CURATED_ITHOR_SCENES]
    write_scene_list(args.output, scenes)
    print(f"Wrote {len(scenes)} scenes to {args.output}")
    for name, room in CURATED_ITHOR_SCENES:
        print(f"  {name}  ({room})")


if __name__ == "__main__":
    main()
