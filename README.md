# AI2-THOR Hazard Scenes

Unity PhysX hazard demonstrations for AI2-THOR (iTHOR), covering one-shot demos (SIM-04) and parameterized hazard scenes (SIM-05).

Run commands from the **repository root**.

## Pinned environment (SIM-01)

| Component | Locked version |
| --- | --- |
| Python | 3.12.x |
| ai2thor | 5.0.0 |
| Unity build | `f0825767cd50d69f666c7f282e54abfe58f1e917` |

## Install

```bash
python3.12 -m venv .venv-ai2thor
source .venv-ai2thor/bin/activate
pip install -r ai2thor_pipeline/requirements.lock.txt
```

On first `Controller()` init, ai2thor auto-downloads the pinned Unity build (~500 MB) into `~/.ai2thor/releases/thor-OSXIntel64-<commit>/`. On Apple Silicon macOS the build runs as OSXIntel64 via Rosetta.

**ffmpeg** is required for H.264 video finalization (QuickTime / IDE preview). Install via Homebrew if needed: `brew install ffmpeg`.

## Smoke test (SIM-01)

One-command reset / step / render verification:

```bash
python3 ai2thor_pipeline/00_smoke_test.py --scene FloorPlan1
```

Outputs under `output_ai2thor/smoke_test/`:

- `smoke_test_<Scene>.mp4` — short FPV clip from the fixed action sequence
- `smoke_test_<Scene>.summary.json` — version lock, per-action success, frame probe
- `smoke_test_<Scene>.log` — text log

Exits nonzero if ai2thor or Unity COMMIT_ID does not match the pinned lock.

## One-shot hazard demos

```bash
python3 ai2thor_pipeline/08_hazard_demos.py all --scene FloorPlan1
```

Individual demos: `falling`, `blocked`, `smoke`.

## Parameterized hazard scenes

```bash
python3 ai2thor_pipeline/09_hazard_scenes.py all --scene FloorPlan1 --severity 0.7 --seed 0
```

Individual families: `smoke`, `earthquake`, `obstruction`.

Options: `--severity`, `--seed`, `--onset`, `--ticks`, `--fps`.

## Outputs

All hazard artifacts are written under `output_ai2thor/hazards/`:

- `falling_<Scene>.mp4`, `blocked_<Scene>.mp4`, `smoke_<Scene>.mp4` — one-shot demos
- `scene_smoke_<Scene>.mp4`, `scene_earthquake_<Scene>.mp4`, `scene_obstruction_<Scene>.mp4` — parameterized scenes
- matching `*.summary.json` and sample PNG stills

See [ai2thor_pipeline/UNITY_PHYSICS.md](ai2thor_pipeline/UNITY_PHYSICS.md) for the API-vs-Unity-C# compatibility matrix and hazard propagation rules.
