# AI2-THOR Pipeline (iTHOR)

Parallel pipeline to the BEHAVIOR-1K / OmniGibson workflow, using **iTHOR** floor plans and AI2-THOR native navigation (`GetReachablePositions`, `GetShortestPathToPoint`, discrete stepping).

Run all commands from the **repository root** unless noted.

## Stage 0: Install

```bash
python3 -m venv .venv-ai2thor
source .venv-ai2thor/bin/activate
pip install -r ai2thor_pipeline/requirements.txt
```

The Unity build downloads automatically on first `Controller()` init (~500 MB).

## Stage 1: Curate and smoke-test scenes

```bash
python3 ai2thor_pipeline/01_list_scenes.py
python3 ai2thor_pipeline/02_load_scenes.py
```

Writes `ai2thor_pipeline/selected_scenes.txt` (10 iTHOR scenes across kitchen / living / bedroom / bathroom).

## Stage 2: Scene graphs

```bash
python3 ai2thor_pipeline/03_build_scene_graphs.py
```

Outputs per scene under `output_ai2thor/scene_graphs/<Scene>/`:
- `scene_graph.json` — object/receptacle graph
- `scene_graph.png`, `reachable_map.png`

## Stage 3: Navigation paths

```bash
python3 ai2thor_pipeline/04_build_nav_paths.py
```

Outputs `nav_paths.json`, `nav_paths_overlay.png` next to each scene graph.

## Stage 4: Autonomous navigation + FPV video

```bash
python3 ai2thor_pipeline/05_autonomous_nav.py --scene FloorPlan1 --record --once
```

Options:
- `--headless` — use CloudRendering on Linux (true windowless)
- `--short` — cap steps for smoke test
- `--record` — write FPV mp4 from `event.frame` (offscreen render, not screen capture)

Outputs under `output_ai2thor/`:
- `autonomous_nav_<Scene>_fpv.mp4`
- `autonomous_nav_<Scene>_nav.csv`
- `autonomous_nav_<Scene>_events.log`
- `autonomous_nav_<Scene>_summary.json`

## Stage 5: Gallery stills

```bash
python3 ai2thor_pipeline/06_render_views.py --scene FloorPlan1
```

Writes RGB/depth stills to `output_ai2thor/robot_views/<Scene>/`.

## Stage 7: Path plots

```bash
python3 ai2thor_pipeline/07_plot_paths.py --scene FloorPlan1
```

Writes `output_ai2thor/<Scene>_marked_path.png`.

## Stage 8: Unity physics hazard demos (SIM-04)

Demonstrates Unity PhysX manipulation through AI2-THOR Python actions — no Unity Editor required for these three prototypes:

```bash
python3 ai2thor_pipeline/08_hazard_demos.py all --scene FloorPlan1
```

Individual demos:

```bash
python3 ai2thor_pipeline/08_hazard_demos.py falling --scene FloorPlan1
python3 ai2thor_pipeline/08_hazard_demos.py blocked --scene FloorPlan1
python3 ai2thor_pipeline/08_hazard_demos.py smoke --scene FloorPlan1
```

Outputs under `output_ai2thor/hazards/`:

- `falling_<Scene>.mp4` — drop/impulse/break + manual PhysX stepping
- `blocked_<Scene>.mp4` — `SetObjectPoses` obstruction, `MoveAhead` before/after
- `smoke_<Scene>.mp4` — image-space visibility degradation overlay
- matching `*.summary.json` and sample PNG stills per demo

See [UNITY_PHYSICS.md](UNITY_PHYSICS.md) for the SIM-03 API-vs-Unity-C# compatibility matrix and feasibility notes.

## Stage 9: Parameterized hazard scenes (SIM-05, proposal section 3.1.1)

Extends the Stage 8 demos into parameterized, causally evolving scenes. Each hazard family exposes latent variables (`severity`, `onset`, spread/growth, `seed`) and a per-tick propagation rule, and renders an MP4 that composites the first-person view with an overhead map view.

```bash
python3 ai2thor_pipeline/09_hazard_scenes.py all --scene FloorPlan1 --severity 0.7 --seed 0
```

Individual families:

```bash
python3 ai2thor_pipeline/09_hazard_scenes.py smoke --scene FloorPlan1
python3 ai2thor_pipeline/09_hazard_scenes.py earthquake --scene FloorPlan1
python3 ai2thor_pipeline/09_hazard_scenes.py obstruction --scene FloorPlan1
```

Options: `--severity` (0-1), `--seed`, `--onset`, `--ticks`, `--fps` (override the per-scene writer FPS; earthquake defaults to 30 fps with every physics step rendered, smoke/obstruction to 10 fps).

Outputs under `output_ai2thor/hazards/`:

- `scene_smoke_<Scene>.mp4` — radial smoke density degrades visibility; objects ignite past the heat threshold
- `scene_earthquake_<Scene>.mp4` — synchronized oscillating impulses (ground-shake model) topple/break objects at 30 fps; image-space camera shake; reachable-count change
- `scene_obstruction_<Scene>.mp4` — objects accumulate in a passage; connector goes open -> blocked
- matching `*.summary.json` with the full `HazardConfig`, per-tick trace, and feasibility evidence

Latent-variable schema and propagation rules are documented in [UNITY_PHYSICS.md](UNITY_PHYSICS.md). Note: the earthquake scene applies many per-object impulses and takes several minutes at default tick counts.

## Verification

Full chain on `FloorPlan1`:

```bash
python3 ai2thor_pipeline/03_build_scene_graphs.py --scenes FloorPlan1
python3 ai2thor_pipeline/04_build_nav_paths.py --scenes FloorPlan1
python3 ai2thor_pipeline/05_autonomous_nav.py --scene FloorPlan1 --record --once
```

Success: `summary.json` shows all tour anchors reached; FPV mp4 has frames > 0.

## Notes

- iTHOR scenes are **single rooms**; the goal tour uses spread-out anchor points within one floor plan (analog to the Benevolence x1–x7 tour).
- Original OmniGibson scripts and `output/` are unchanged.
- EC2 / DCV shell scripts are not needed for this pipeline.
