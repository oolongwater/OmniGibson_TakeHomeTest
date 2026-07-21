# AI2-THOR Hazard Scenes

Unity PhysX hazard demonstrations through AI2-THOR Python actions — no Unity Editor required.

Run all commands from the **repository root**.

## Pinned environment (SIM-01)

| Component | Locked version |
| --- | --- |
| Python | 3.12.x |
| ai2thor | 5.0.0 |
| Unity build COMMIT_ID | `f0825767cd50d69f666c7f282e54abfe58f1e917` |

Lockfiles:

- [requirements.txt](requirements.txt) — direct dependencies (exact pins)
- [requirements.lock.txt](requirements.lock.txt) — full transitive lock (35 packages)

## Install

```bash
python3.12 -m venv .venv-ai2thor
source .venv-ai2thor/bin/activate
pip install -r ai2thor_pipeline/requirements.lock.txt
```

The Unity build downloads automatically on first `Controller()` init (~500 MB) into `~/.ai2thor/releases/`. On Apple Silicon macOS the pinned build is `thor-OSXIntel64-<commit>` and runs via Rosetta.

**ffmpeg** is required for H.264 video finalization. Install via Homebrew if needed: `brew install ffmpeg`.

## Smoke test (SIM-01)

One-command reset / step / render verification:

```bash
python3 ai2thor_pipeline/00_smoke_test.py --scene FloorPlan1
```

Options: `--headless` (Linux CloudRendering), `--width`, `--height`.

Outputs under `output_ai2thor/smoke_test/`:

- `smoke_test_<Scene>.mp4`
- `smoke_test_<Scene>.summary.json`
- `smoke_test_<Scene>.log`
- sample PNG still

The script hard-fails if `ai2thor.__version__` or `ai2thor.build.COMMIT_ID` does not match the pinned lock.

## One-shot hazard demos (SIM-04)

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
- `blocked_<Scene>.mp4` — obstruction placement, `MoveAhead` before/after
- `smoke_<Scene>.mp4` — image-space visibility degradation overlay
- matching `*.summary.json` and sample PNG stills per demo

## Parameterized hazard scenes (SIM-05, proposal section 3.1.1)

```bash
python3 ai2thor_pipeline/09_hazard_scenes.py all --scene FloorPlan1 --severity 0.7 --seed 0
```

Individual families:

```bash
python3 ai2thor_pipeline/09_hazard_scenes.py smoke --scene FloorPlan1
python3 ai2thor_pipeline/09_hazard_scenes.py earthquake --scene FloorPlan1
python3 ai2thor_pipeline/09_hazard_scenes.py obstruction --scene FloorPlan1
```

Options: `--severity` (0-1), `--seed`, `--onset`, `--ticks`, `--fps` (earthquake defaults to 30 fps with every physics step rendered; smoke/obstruction to 10 fps).

Outputs under `output_ai2thor/hazards/`:

- `scene_smoke_<Scene>.mp4` — radial smoke density degrades visibility; objects ignite past the heat threshold
- `scene_earthquake_<Scene>.mp4` — synchronized oscillating impulses topple/break objects at 30 fps; image-space camera shake
- `scene_obstruction_<Scene>.mp4` — objects accumulate in a passage; connector goes open -> blocked
- matching `*.summary.json` with the full `HazardConfig`, per-tick trace, and feasibility evidence

See [UNITY_PHYSICS.md](UNITY_PHYSICS.md) for the SIM-03 API-vs-Unity-C# compatibility matrix, latent-variable schema, and propagation rules.
