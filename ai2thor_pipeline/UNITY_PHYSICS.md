# Unity Physics in AI2-THOR (SIM-03 / SIM-04)

This document explains how to manipulate the Unity PhysX engine that AI2-THOR uses, using **Python action-dispatch only** (no Unity Editor install). It supports proposal tasks **SIM-03** (feature-compatibility matrix) and **SIM-04** (three hazard prototypes).

## Architecture

```
Python client (ai2thor.controller.Controller.step)
        │  action string + kwargs
        ▼
AI2-THOR Unity build (PhysX rigidbody simulation)
        │  event.frame (RGB), event.metadata (objects, agent, success)
        ▼
Demo scripts capture video + state deltas
```

AI2-THOR scenes run inside a Unity player. Object motion, collisions, and support relations are handled by **Unity PhysX**. The Python client does not implement physics; it sends actions such as `AdvancePhysicsStep`, `DropHandObject`, and `SetObjectPoses` into the Unity build.

## SIM-03 Feature-Compatibility Matrix

| Capability | Python action-dispatch (prebuilt AI2-THOR) | Unity C# custom build required |
| --- | --- | --- |
| Manual deterministic physics stepping | `PausePhysicsAutoSim`, `AdvancePhysicsStep(timeStep=...)` | Optional custom timestep policies |
| Gravity / rigidbody drop | `DropHandObject`, `ThrowObject` | Custom mass/drag curves |
| Applied force / impulse | `TouchThenApplyForce`, `PushObject`, `ApplyForceObject` | Continuous force fields, earthquake shaker scripts |
| Break / debris | `BreakObject`, `SliceObject` | New fracture assets, particle debris |
| Reposition / spawn obstruction | `SetObjectPoses`, `PlaceObjectAtPoint`, `TeleportObject` (collision-checked) | New prefabs, procedural debris meshes |
| Mass / stability tuning | `SetMassProperties` | Per-object stability components |
| Object state toggles | `OpenObject`, `CloseObject`, `ToggleObjectOn/Off` | Custom hazard state machines |
| Reachability / path re-query | `GetReachablePositions`, `GetShortestPathToPoint` | Runtime NavMesh rebake |
| Navigation collision response | `MoveAhead` success/failure from PhysX collisions | Custom agent collider shapes |
| RGB observation stream | `event.frame` each step | Custom camera shaders |
| Depth observation stream | `renderDepthImage=True` | Custom depth/noise models |
| Smoke / fire volumetrics | **Not available** — use image-space overlay or post-process | Particle systems, volumetric fog shaders |
| Progressive connector blocking over time | Partial — instant placement via `SetObjectPoses`; growth needs C# | Animated obstacle growth, sliding debris |
| Deterministic replay logging | Metadata snapshots + action trace | Custom Unity-side state serializers |

### API boundary rule of thumb

If the effect can be expressed as **(a)** applying an existing AI2-THOR action to an existing scene object, or **(b)** post-processing `event.frame`, it works with the prebuilt engine. If it requires **new geometry, shaders, particle systems, or simulation rules**, it needs cloning [allenai/ai2thor](https://github.com/allenai/ai2thor), editing Unity C#, and rebuilding the player.

## Runnable demos (SIM-04)

Run from repository root:

```bash
source .venv-ai2thor/bin/activate
python3 ai2thor_pipeline/08_hazard_demos.py all --scene FloorPlan1
```

Individual demos:

```bash
python3 ai2thor_pipeline/08_hazard_demos.py falling --scene FloorPlan1
python3 ai2thor_pipeline/08_hazard_demos.py blocked --scene FloorPlan1
python3 ai2thor_pipeline/08_hazard_demos.py smoke --scene FloorPlan1
```

Outputs land in `output_ai2thor/hazards/`:

| Demo | Video | Summary |
| --- | --- | --- |
| Falling / impact | `falling_FloorPlan1.mp4` | `falling_FloorPlan1.summary.json` |
| Blocked passage | `blocked_FloorPlan1.mp4` | `blocked_FloorPlan1.summary.json` |
| Smoke / visibility | `smoke_FloorPlan1.mp4` | `smoke_FloorPlan1.summary.json` |

Each summary includes sample PNG stills and feasibility evidence.

## Demo 1 — Falling / impact-like hazard

**Unity mechanism:** Pick up objects (`PickupObject` + `forceAction=True`), release them (`DropHandObject`), optionally break an object (`BreakObject`), apply impulses (`TouchThenApplyForce`), then integrate PhysX with `PausePhysicsAutoSim` + repeated `AdvancePhysicsStep`.

**Latent properties perturbed:** object support (held → unsupported), stability (impulses), structural integrity (`isBroken`).

**Observable propagation:** object positions change; items fall to floor; broken object state changes.

### Four feasibility questions

| Question | Answer |
| --- | --- |
| Can it be rendered? | Yes — RGB frames capture falling/debris motion. |
| Can it alter simulator state? | Yes — `event.metadata["objects"]` positions and `isBroken` change. |
| Can the robot sense the consequence? | Yes — RGB/depth show moved/fallen objects; metadata exposes new poses. |
| Can it change planning or task success? | Yes — fallen objects can obstruct paths or occlude targets. |

**Unity-side code required:** No (prebuilt AI2-THOR actions only).

## Demo 2 — Blocked-passage / progressive obstruction

**Unity mechanism:** Find a pose where `MoveAhead` succeeds, move a `Stool` into the choke point with `SetObjectPoses`, settle with manual PhysX steps, then re-attempt `MoveAhead`.

**Latent properties perturbed:** connector clearance / traversability.

**Observable propagation:** `MoveAhead` transitions from success to failure; collision error in metadata.

### Four feasibility questions

| Question | Answer |
| --- | --- |
| Can it be rendered? | Yes — agent view shows obstacle blocking forward path. |
| Can it alter simulator state? | Yes — object pose changes; navigation action outcome changes. |
| Can the robot sense the consequence? | Yes — collision failure + visual occlusion of free space. |
| Can it change planning or task success? | Yes — direct traversability change; graph edge should become `blocked`. |

**Unity-side code required:** No for instant blockage. Yes for *progressive* growth (e.g. debris pile expanding over time).

## Demo 3 — Smoke / visibility degradation

**Unity mechanism (API-only approximation):** Agent rotates/holds while Python composites a growing fog overlay onto each `event.frame` (`apply_fog_overlay`). Visibility metric = `1 - density`.

**Latent properties perturbed (conceptual):** local visibility / observation confidence.

**Observable propagation:** RGB contrast drops; visibility score decreases in summary trace.

### Four feasibility questions

| Question | Answer |
| --- | --- |
| Can it be rendered? | Yes — degraded RGB is visible in FPV video. |
| Can it alter simulator state? | Not in Unity physics state (overlay is post-processed). |
| Can the robot sense the consequence? | Yes — degraded RGB/depth-like sensing from obscured frames. |
| Can it change planning or task success? | Yes — visibility/confidence penalties can trigger replanning or skip regions. |

**Unity-side code required:** Yes for physically grounded smoke (particle emission, light scattering, depth noise tied to density field). The current demo is an honest API-only stand-in noted in summaries.

## Key actions reference (AI2-THOR 5.0.0, verified locally)

```python
controller.step(action="PausePhysicsAutoSim")
controller.step(action="AdvancePhysicsStep", timeStep=0.05)
controller.step(action="UnpausePhysicsAutoSim")

controller.step(action="PickupObject", objectId=obj_id, forceAction=True)
controller.step(action="DropHandObject")

controller.step(action="TouchThenApplyForce", objectId=obj_id,
                direction={"x": 0, "y": 0, "z": 1}, forceMagnitude=180.0, forceAction=True)

controller.step(action="BreakObject", objectId=obj_id, forceAction=True)

controller.step(action="SetObjectPoses", objectPoses=[{
    "objectName": obj["name"],
    "position": {"x": 0.0, "y": 0.0, "z": 0.5},
    "rotation": obj["rotation"],
}])
```

**Notes from local probing:**

- `PickupObject` / force actions need `forceAction=True` when the object is not in the visibility cone.
- `AdvancePhysicsStep` only works while auto-simulation is paused.
- `TeleportObject` can fail on collision (`"... is colliding with ..."`); `SetObjectPoses` is more reliable for a single deliberate placement.
- **`SetObjectPoses` removes every moveable/pickupable object not in the list.** It is a whole-scene pose reset, not an incremental move. To move one object while keeping the rest, use `PlaceObjectAtPoint` (used by the progressive-obstruction scene to accumulate a pile without deleting other objects).
- `PlaceObjectAtPoint` fails with "Spawn area not clear" if the target overlaps the agent, a wall, or another object; the obstruction scene tries several candidate slots per placement.
- Always read `event.metadata["lastActionSuccess"]` and `errorMessage` when validating an action on a new scene.

## Mapping to proposal hazard families

| Proposal hazard family | Demo | Latent variables (conceptual) | Propagation |
| --- | --- | --- | --- |
| Earthquake / impact-like | `falling` | support, stability, integrity | objects fall/break; debris alters layout |
| Progressive obstruction | `blocked` | clearance, connector state | passage open → blocked |
| Smoke / fire-like | `smoke` | density, visibility | observation confidence decreases |

## Parameterized hazard scenes (proposal section 3.1.1)

The three one-shot demos above (SIM-04) are extended into **parameterized, causally
evolving scenes** (the SIM-05 direction) in [hazard_model.py](hazard_model.py) and the
runner [09_hazard_scenes.py](09_hazard_scenes.py). Each family exposes latent variables
via `HazardConfig` and a transparent per-tick propagation rule, and renders an MP4 that
composites the agent first-person view with an overhead map view.

Run:

```bash
python3 ai2thor_pipeline/09_hazard_scenes.py all --scene FloorPlan1 --severity 0.7 --seed 0
# or one family:
python3 ai2thor_pipeline/09_hazard_scenes.py smoke --scene FloorPlan1
python3 ai2thor_pipeline/09_hazard_scenes.py earthquake --scene FloorPlan1
python3 ai2thor_pipeline/09_hazard_scenes.py obstruction --scene FloorPlan1
```

Outputs under `output_ai2thor/hazards/`: `scene_<family>_<Scene>.mp4`, matching
`*.summary.json` (full `HazardConfig` + per-tick trace + feasibility), and sample stills.

**Per-scene capture profiles** (writer FPS, substeps/tick, paused regime, PhysX time step) live
in `SCENE_CAPTURE_PROFILES` in `09_hazard_scenes.py`:

| Scene | FPS | Substeps/tick | Regime | `time_step` |
| --- | --- | --- | --- | --- |
| earthquake | 30 | 8 | held paused (every step rendered) | 1/30 |
| smoke / obstruction | 10 | 3 | pause/advance/unpause per tick | 0.05 |

Override the writer FPS for any run with `--fps N`. The chosen profile is recorded under
`capture_profile` in each `*.summary.json`.

### Shared latent variables (`HazardConfig`)

| Field | Meaning |
| --- | --- |
| `hazard_type` | `smoke` / `earthquake` / `obstruction` |
| `onset_step` | tick at which the hazard begins |
| `severity` | 0-1 master intensity (scales density, impulse) |
| `total_ticks` | number of propagation ticks |
| `seed` | RNG seed for reproducibility |
| `source_position` | hazard origin (auto-selected if unset) |

### Smoke / fire-like (`SmokeFireHazard`)

- Latents: `emission_rate`, `spread_rate`, `heat_threshold`, `access_density_cutoff`, source position.
- Rule: `source_density` rises over time (capped by severity); a smoke `radius` grows from the
  source; agent-local density = source_density * falloff(distance/radius). Agent-local density
  drives the image-space fog overlay. Any breakable object whose local density exceeds
  `heat_threshold` is ignited via real PhysX `BreakObject`. Per-tick trace logs `visibility`
  (`1 - density`) and an `access_invalidated` flag past `access_density_cutoff`.
- Boundary: visibility degradation is an image-space overlay (true volumetric smoke needs Unity C#);
  object ignition is a real simulator state change.

### Earthquake / impact-like (`EarthquakeHazard`)

- Latents: `impulse_base_newtons` x severity, per-object stability (mass-scaled),
  `integrity_threshold`, `shake_period_ticks`, `shake_axis_deg`, `impulse_scale`,
  `shake_pixels`, seed.
- Rule (synchronized ground-shake model): a shaking floor is, in the room frame, one
  *synchronized pseudo-force* on every object. Each tick computes
  `phase = sin(2*pi*step/shake_period_ticks)`; **all** un-broken movable objects receive a
  `DirectionalPush` along one shared shake axis (`shake_axis_deg` when `phase >= 0`, flipped
  180 deg otherwise) with magnitude `impulse_base_newtons * severity * abs(phase) * impulse_scale`.
  PhysX integrates each object's fall from its own position — no per-object trajectory is
  computed, so nothing teleports. Cumulative impulse past `integrity_threshold` triggers
  `BreakObject` (debris). Finalize settles physics and diffs object states; reachable-position
  count is compared before/after (traversability change).
- Smoothness / no teleporting: the runner pauses PhysX **once** at scene start and never
  unpauses between ticks (`hold_paused`), so zero simulation time passes un-rendered; every
  `AdvancePhysicsStep` is captured. Camera shake is an **image-space** FPV shift
  (`render_shift`, +-`shake_pixels` scaled by `phase`) — the agent pose never jitters.
- Viewpoint: `setup()` scores subsampled reachable poses x 8 yaws by how many movable
  (preferably elevated) objects fall inside a ~80 deg FOV wedge within 4 m, then teleports to the
  best pose and `LookDown` ~18 deg so falling objects stay in frame.
- Boundary: whole-*environment* oscillation (moving the scene root / `Physics.gravity`) would need
  Unity C#; the synchronized per-object impulse + full frame capture above is the API-side
  equivalent and is fully client-driven (no Unity C#).

### Progressive obstruction (`ProgressiveObstructionHazard`)

- Latents: spawn chokepoint (from `find_moveahead_success_pose`), `growth_rate`
  (placements per tick), `constrained_cost_ratio`.
- Rule: every `round(1/growth_rate)` ticks a blocker is placed into the passage with
  `PlaceObjectAtPoint`, largest object dead-centre first (to block `MoveAhead`), then smaller
  objects into widely-spaced side/back slots to grow a visible pile. Each tick re-tests
  `MoveAhead` and path cost (`GetShortestPathToPoint`), driving the connector state machine
  `open -> constrained -> blocked`.
- FPV aim: `aim_at_pile()` (called in `setup()` and after every tick's tests) yaws the agent toward
  the placed-object centroid (or the slot centre ahead before anything is placed) and `LookDown`
  ~30 deg, so every captured FPV frame is framed on the accumulation spot rather than the door.
- Boundary: instant per-object placement is API-side; smoothly *animated* growth would need Unity C#.

## Next steps toward SIM-05 / SIM-06

1. Persist the `HazardConfig` schema and per-tick trace as the hazard-config artifact (done in summaries).
2. Feed the timestamped graph attribute changes (connector `blocked`, region `visibility`) into the scene graph.
3. For volumetric smoke or smoothly animated debris growth, plan a custom Unity build path and extend the matrix.
