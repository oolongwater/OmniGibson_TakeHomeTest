#!/usr/bin/env python3
"""Stage 1b: smoke-test loading each selected iTHOR scene."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow imports from ai2thor_pipeline/
sys.path.insert(0, str(Path(__file__).resolve().parent))

from thor_utils import load_scene_list, make_controller, repo_root


def smoke_scene(scene: str, headless: bool) -> bool:
    controller = None
    try:
        controller = make_controller(scene, headless=headless)
        ev = controller.step(action="Pass")
        ok = ev.metadata.get("lastActionSuccess", False)
        ev = controller.step(action="MoveAhead")
        # MoveAhead may fail near spawn; scene load success is what we care about
        loaded = ev.metadata.get("sceneName") == scene or scene in str(ev.metadata.get("sceneName", ""))
        return ok and loaded
    except Exception as e:
        print(f"  FAIL {scene}: {e}")
        return False
    finally:
        if controller is not None:
            controller.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test iTHOR scene loading.")
    parser.add_argument(
        "--scenes-file",
        type=Path,
        default=repo_root() / "ai2thor_pipeline" / "selected_scenes.txt",
    )
    parser.add_argument("--headless", action="store_true", help="CloudRendering on Linux.")
    parser.add_argument("--scenes", nargs="*", help="Override scene list.")
    args = parser.parse_args()

    scenes = args.scenes if args.scenes else load_scene_list(args.scenes_file)
    if not scenes:
        print("No scenes to test.")
        sys.exit(1)

    passed = 0
    for scene in scenes:
        print(f"[LOAD] {scene} ...", end=" ", flush=True)
        if smoke_scene(scene, args.headless):
            print("OK")
            passed += 1
        else:
            print("FAIL")

    print(f"\nSummary: {passed}/{len(scenes)} scenes loaded.")
    sys.exit(0 if passed == len(scenes) else 1)


if __name__ == "__main__":
    main()
