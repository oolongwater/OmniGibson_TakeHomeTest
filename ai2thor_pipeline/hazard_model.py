"""Parameterized hazard families for AI2-THOR (proposal section 3.1.1).

Each hazard exposes latent variables via HazardConfig and a transparent
per-tick propagation rule via tick(). This is the SIM-05 direction built on
the verified SIM-04 PhysX primitives in hazard_utils.py.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any

from hazard_utils import (
    diff_states,
    find_object,
    find_objects,
    object_state_snapshot,
    settle_physics,
    visibility_metric_from_density,
)
from thor_utils import (
    agent_pose,
    distance_xz,
    get_reachable_positions,
    teleport,
    yaw_toward,
)

BREAKABLE_HINT_TYPES = ("Bottle", "Bowl", "Mug", "Plate", "Cup", "Egg", "Vase", "Pan", "Pot")
BLOCKER_TYPES = ("Stool", "GarbageCan", "Chair", "Box", "Pot", "Pan", "Bowl")


@dataclass
class HazardConfig:
    """Latent-variable configuration shared across hazard families."""

    hazard_type: str
    scene: str = "FloorPlan1"
    onset_step: int = 3
    severity: float = 0.7
    total_ticks: int = 40
    seed: int = 0
    source_position: dict[str, float] | None = None

    # smoke / fire-like
    emission_rate: float = 0.05
    spread_rate: float = 0.12
    heat_threshold: float = 0.55
    access_density_cutoff: float = 0.6

    # earthquake / impact-like
    impulse_base_newtons: float = 70.0
    integrity_threshold: float = 4.0
    shake_period_ticks: int = 6
    shake_axis_deg: float = 90.0
    impulse_scale: float = 0.16
    shake_pixels: int = 7

    # progressive obstruction
    growth_rate: float = 0.25
    constrained_cost_ratio: float = 1.1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _dist(a: dict[str, float], b: dict[str, float]) -> float:
    return distance_xz(float(a["x"]), float(a["z"]), float(b["x"]), float(b["z"]))


class SmokeFireHazard:
    """Radial density field grows from a source; degrades visibility and can ignite objects.

    Latents: source position, emission rate, spread rate, density field, heat threshold.
    Propagation: density rises over time and spreads outward; agent-local density drives
    visibility degradation; objects past the heat threshold break (object-state change).
    """

    def __init__(self, config: HazardConfig):
        self.config = config
        self.source: dict[str, float] = {}
        self.baseline: dict[str, dict[str, Any]] = {}
        self.broken_ids: set[str] = set()
        self.render_density: float = 0.0

    def total_steps(self) -> int:
        return self.config.total_ticks

    def setup(self, controller) -> dict[str, Any]:
        event = controller.last_event
        self.baseline = object_state_snapshot(event)

        if self.config.source_position is not None:
            self.source = dict(self.config.source_position)
        else:
            candidate = None
            for obj_type in BREAKABLE_HINT_TYPES:
                candidate = find_object(event, object_type=obj_type)
                if candidate is not None:
                    break
            if candidate is None:
                candidate = find_objects(event, predicate=lambda o: o.get("breakable"))
                candidate = candidate[0] if candidate else None
            if candidate is not None:
                self.source = dict(candidate["position"])
            else:
                agent = event.metadata["agent"]["position"]
                self.source = dict(agent)
        self.config.source_position = dict(self.source)

        reachable = get_reachable_positions(controller)
        viewpoint = None
        best = -1.0
        for point in reachable:
            d = _dist(point, self.source)
            if 1.2 <= d <= 2.2 and d > best:
                best = d
                viewpoint = point
        if viewpoint is None and reachable:
            viewpoint = min(reachable, key=lambda p: abs(_dist(p, self.source) - 1.6))
        if viewpoint is not None:
            yaw = yaw_toward(
                float(viewpoint["x"]), float(viewpoint["z"]),
                float(self.source["x"]), float(self.source["z"]),
            )
            teleport(
                controller,
                float(viewpoint["x"]), float(viewpoint["y"]), float(viewpoint["z"]),
                yaw=yaw,
            )
            controller.step(action="LookDown", degrees=15)

        return {"source_position": self.source, "num_breakable": len(
            find_objects(event, predicate=lambda o: o.get("breakable"))
        )}

    def _density_at(self, point: dict[str, float], step: int) -> tuple[float, float]:
        cfg = self.config
        elapsed = max(0, step - cfg.onset_step)
        source_density = min(cfg.severity, cfg.emission_rate * cfg.severity * elapsed * 4.0)
        radius = cfg.spread_rate * elapsed
        dist = _dist(point, self.source)
        if radius <= 1e-6:
            return (source_density if dist < 0.3 else 0.0), radius
        # smoke front: once the expanding front passes a point it fills to the
        # source density; a soft edge gives a gradient just ahead of the front.
        reach = max(0.0, min(1.0, (radius - dist) / 0.6 + 1.0)) if dist > radius else 1.0
        return source_density * reach, radius

    def tick(self, controller, step: int) -> dict[str, Any]:
        event = controller.last_event
        agent = event.metadata["agent"]["position"]
        agent_density, radius = self._density_at(agent, step)
        agent_density = float(max(0.0, min(1.0, agent_density)))
        self.render_density = agent_density

        ignited: list[dict[str, Any]] = []
        for obj in find_objects(event, predicate=lambda o: o.get("breakable")):
            if obj["objectId"] in self.broken_ids or obj.get("isBroken"):
                continue
            local_density, _ = self._density_at(obj["position"], step)
            if local_density >= self.config.heat_threshold:
                res = controller.step(
                    action="BreakObject", objectId=obj["objectId"], forceAction=True
                )
                if res.metadata.get("lastActionSuccess", False):
                    self.broken_ids.add(obj["objectId"])
                    ignited.append({"objectId": obj["objectId"], "objectType": obj["objectType"],
                                    "local_density": round(local_density, 4)})

        visibility = visibility_metric_from_density(agent_density)
        access_invalidated = agent_density >= self.config.access_density_cutoff
        return {
            "step": step,
            "source_density": round(min(self.config.severity, self._density_at(self.source, step)[0]), 4),
            "smoke_radius_m": round(radius, 4),
            "agent_density": round(agent_density, 4),
            "visibility": visibility,
            "access_invalidated": access_invalidated,
            "ignited_objects": ignited,
            "num_broken_total": len(self.broken_ids),
        }

    def finalize(self, controller) -> dict[str, Any]:
        after = object_state_snapshot(controller.last_event)
        return {
            "broken_object_ids": sorted(self.broken_ids),
            "state_changes": diff_states(self.baseline, after)[:12],
            "feasibility": {
                "can_render": True,
                "can_alter_simulator_state": len(self.broken_ids) > 0,
                "robot_can_sense_consequence": True,
                "changes_planning_or_task_success": True,
            },
            "unity_side_code_required": True,
            "unity_side_note": (
                "Visibility degradation is an image-space overlay; true volumetric smoke "
                "needs custom Unity C#. Object ignition uses real PhysX BreakObject."
            ),
        }


class EarthquakeHazard:
    """Seeded impulses shake movable objects; high cumulative impact breaks them.

    Latents: disturbance magnitude (severity), per-object stability, integrity threshold, seed.
    Propagation: objects move/fall, support relations break, debris appears; traversability changes.
    """

    def __init__(self, config: HazardConfig):
        self.config = config
        self.rng = random.Random(config.seed)
        self.baseline: dict[str, dict[str, Any]] = {}
        self.cumulative_impulse: dict[str, float] = {}
        self.broken_ids: set[str] = set()
        self.movable_ids: list[str] = []
        self.reachable_before: int = 0
        self.viewpoint: dict[str, float] | None = None
        self.view_yaw: float = 0.0
        self.render_density = 0.0
        self.render_shift: tuple[int, int] = (0, 0)

    def total_steps(self) -> int:
        return self.config.total_ticks

    def _score_pose(
        self, movable: list[dict[str, Any]], px: float, pz: float, yaw: float
    ) -> float:
        """Reward poses that frame many (preferably elevated) movable objects."""
        score = 0.0
        for obj in movable:
            pos = obj.get("position") or {}
            dx = float(pos.get("x", 0.0)) - px
            dz = float(pos.get("z", 0.0)) - pz
            dist = math.hypot(dx, dz)
            if dist > 4.0 or dist < 0.4:
                continue
            bearing = math.degrees(math.atan2(dx, dz))  # 0 == +z
            rel = abs((bearing - yaw + 180.0) % 360.0 - 180.0)
            if rel > 40.0:  # outside ~80 deg horizontal FOV wedge
                continue
            elevated = 1.0 if float(pos.get("y", 0.0)) > 0.45 else 0.4
            score += elevated / (0.5 + dist)
        return score

    def setup(self, controller) -> dict[str, Any]:
        event = controller.last_event
        self.baseline = object_state_snapshot(event)
        self.reachable_before = len(get_reachable_positions(controller))

        movable = find_objects(
            event, predicate=lambda o: o.get("pickupable") or o.get("moveable")
        )
        self.movable_ids = [o["objectId"] for o in movable]

        # viewpoint: scored search over subsampled reachable poses x 8 yaws;
        # pick the pose that frames the most (preferably elevated) movable objects.
        reachable = get_reachable_positions(controller)
        best_score = -1.0
        if movable and reachable:
            candidates = reachable[:: max(1, len(reachable) // 60)]
            for p in candidates:
                for yaw in range(0, 360, 45):
                    s = self._score_pose(movable, float(p["x"]), float(p["z"]), float(yaw))
                    if s > best_score:
                        best_score = s
                        self.viewpoint = p
                        self.view_yaw = float(yaw)
            if self.viewpoint is not None:
                teleport(
                    controller,
                    float(self.viewpoint["x"]), float(self.viewpoint["y"]),
                    float(self.viewpoint["z"]),
                    yaw=self.view_yaw,
                )
                controller.step(action="LookDown", degrees=18.0)
        return {
            "num_movable": len(self.movable_ids),
            "reachable_before": self.reachable_before,
            "viewpoint": self.viewpoint,
            "view_yaw": self.view_yaw,
            "viewpoint_score": round(best_score, 4),
        }

    def _active(self, step: int) -> bool:
        cfg = self.config
        return cfg.onset_step <= step < cfg.onset_step + cfg.total_ticks

    def tick(self, controller, step: int) -> dict[str, Any]:
        cfg = self.config
        pushed: list[str] = []
        newly_broken: list[dict[str, Any]] = []

        # sinusoidal ground-shake phase; drives both the impulse direction and
        # the image-space camera shake (no agent teleport jitter).
        period = max(2, cfg.shake_period_ticks)
        phase = math.sin(2.0 * math.pi * step / period)
        self.render_shift = (int(round(phase * cfg.shake_pixels)), 0)
        magnitude = 0.0

        if step >= cfg.onset_step:
            # a shaking floor is, in the room frame, one synchronized pseudo-force
            # on every object: same axis, direction flipping with the phase sign.
            magnitude = cfg.impulse_base_newtons * cfg.severity * abs(phase) * cfg.impulse_scale
            angle = cfg.shake_axis_deg if phase >= 0 else (cfg.shake_axis_deg + 180.0) % 360.0
            event = controller.last_event
            movable = find_objects(
                event, predicate=lambda o: (o.get("pickupable") or o.get("moveable"))
                and not o.get("isBroken"),
            )
            for obj in movable:
                res = controller.step(
                    action="DirectionalPush",
                    objectId=obj["objectId"],
                    moveMagnitude=magnitude,
                    pushAngle=angle,
                    forceAction=True,
                )
                if res.metadata.get("lastActionSuccess", False):
                    pushed.append(obj["objectId"])
                    mass = float(obj.get("mass", 1.0)) or 1.0
                    self.cumulative_impulse[obj["objectId"]] = (
                        self.cumulative_impulse.get(obj["objectId"], 0.0)
                        + magnitude / (100.0 * mass)
                    )
                    if (
                        obj.get("breakable")
                        and obj["objectId"] not in self.broken_ids
                        and self.cumulative_impulse[obj["objectId"]] >= cfg.integrity_threshold
                    ):
                        br = controller.step(
                            action="BreakObject", objectId=obj["objectId"], forceAction=True
                        )
                        if br.metadata.get("lastActionSuccess", False):
                            self.broken_ids.add(obj["objectId"])
                            newly_broken.append(
                                {"objectId": obj["objectId"], "objectType": obj["objectType"]}
                            )

        num_moving = len(
            find_objects(controller.last_event, predicate=lambda o: o.get("isMoving"))
        )
        return {
            "step": step,
            "active": step >= cfg.onset_step,
            "impulse_newtons": round(magnitude, 3),
            "num_pushed": len(pushed),
            "num_moving": num_moving,
            "newly_broken": newly_broken,
            "num_broken_total": len(self.broken_ids),
        }

    def finalize(self, controller) -> dict[str, Any]:
        # restore a clean view and let objects settle
        if self.viewpoint is not None:
            teleport(
                controller,
                float(self.viewpoint["x"]), float(self.viewpoint["y"]), float(self.viewpoint["z"]),
                yaw=self.view_yaw,
            )
            controller.step(action="LookDown", degrees=18.0)
        settle_physics(controller, steps=15)
        after = object_state_snapshot(controller.last_event)
        reachable_after = len(get_reachable_positions(controller))
        changes = diff_states(self.baseline, after)
        return {
            "reachable_before": self.reachable_before,
            "reachable_after": reachable_after,
            "broken_object_ids": sorted(self.broken_ids),
            "num_state_changes": len(changes),
            "state_changes": changes[:12],
            "feasibility": {
                "can_render": True,
                "can_alter_simulator_state": len(changes) > 0,
                "robot_can_sense_consequence": True,
                "changes_planning_or_task_success": True,
            },
            "unity_side_code_required": False,
        }


class ProgressiveObstructionHazard:
    """Objects accumulate in a passage until it becomes blocked.

    Latents: spawn location (chokepoint), growth rate, clearance threshold.
    Propagation: free space shrinks, path cost rises, connector state goes
    open -> constrained -> blocked, requiring replanning.
    """

    def __init__(self, config: HazardConfig):
        self.config = config
        self.rng = random.Random(config.seed)
        self.viewpoint: dict[str, float] = {}
        self.view_yaw: float = 0.0
        self.baseline_cost: float | None = None
        self.blockers: list[dict[str, Any]] = []
        self.slots: list[tuple[float, float]] = []
        self.used_slots: set[int] = set()
        self.placed_poses: list[dict[str, Any]] = []
        self.placed_count: int = 0
        self.edge_state: str = "open"
        self.render_density = 0.0

    def total_steps(self) -> int:
        return self.config.total_ticks

    def _path_cost(self, controller) -> float | None:
        agent = controller.last_event.metadata["agent"]["position"]
        for reach in (2.0, 1.5, 1.0):
            target = {
                "x": agent["x"] + math.sin(math.radians(self.view_yaw)) * reach,
                "y": agent["y"],
                "z": agent["z"] + math.cos(math.radians(self.view_yaw)) * reach,
            }
            ev = controller.step(
                action="GetShortestPathToPoint", position=agent, target=target
            )
            if not ev.metadata.get("lastActionSuccess", False):
                continue
            ret = ev.metadata.get("actionReturn") or {}
            corners = ret.get("corners") or []
            if len(corners) < 2:
                continue
            cost = 0.0
            for i in range(len(corners) - 1):
                cost += _dist(corners[i], corners[i + 1])
            return cost
        return None

    def _remaining_blockers(self, controller) -> list[dict[str, Any]]:
        """Blockers still present and not yet placed (SetObjectPoses-free)."""
        placed_ids = {p["objectId"] for p in self.placed_poses}
        event = controller.last_event
        present = {o["objectId"]: o for o in event.metadata.get("objects") or []}
        out = []
        for b in self.blockers:
            if b["objectId"] in placed_ids:
                continue
            cur = present.get(b["objectId"])
            if cur is not None and (cur.get("moveable") or cur.get("pickupable")):
                out.append(cur)
        return out

    def _moveahead_ok(self, controller) -> bool:
        teleport(
            controller,
            float(self.viewpoint["x"]), float(self.viewpoint["y"]), float(self.viewpoint["z"]),
            yaw=self.view_yaw,
        )
        ok = controller.step(action="MoveAhead").metadata.get("lastActionSuccess", False)
        teleport(
            controller,
            float(self.viewpoint["x"]), float(self.viewpoint["y"]), float(self.viewpoint["z"]),
            yaw=self.view_yaw,
        )
        return bool(ok)

    def _pile_centroid(self) -> dict[str, float]:
        """Where the objects are collating (slot centre ahead until first placed)."""
        if self.placed_poses:
            n = len(self.placed_poses)
            cx = sum(p["position"]["x"] for p in self.placed_poses) / n
            cz = sum(p["position"]["z"] for p in self.placed_poses) / n
            return {"x": cx, "z": cz}
        yaw_rad = math.radians(self.view_yaw)
        return {
            "x": self.viewpoint["x"] + math.sin(yaw_rad) * 0.75,
            "z": self.viewpoint["z"] + math.cos(yaw_rad) * 0.75,
        }

    def aim_at_pile(self, controller, look_down_deg: float = 30.0) -> None:
        """Point the FPV camera at the accumulation spot and tilt down onto it."""
        pile = self._pile_centroid()
        aim_yaw = yaw_toward(
            float(self.viewpoint["x"]), float(self.viewpoint["z"]),
            float(pile["x"]), float(pile["z"]),
        )
        teleport(
            controller,
            float(self.viewpoint["x"]), float(self.viewpoint["y"]), float(self.viewpoint["z"]),
            yaw=aim_yaw,
        )
        controller.step(action="LookDown", degrees=look_down_deg)

    def setup(self, controller) -> dict[str, Any]:
        from hazard_utils import find_moveahead_success_pose

        pose = find_moveahead_success_pose(controller)
        if pose is None:
            raise RuntimeError("No pose where MoveAhead succeeds; cannot site obstruction.")
        point, yaw = pose
        self.viewpoint = dict(point)
        self.view_yaw = float(yaw)
        teleport(
            controller,
            float(point["x"]), float(point["y"]), float(point["z"]), yaw=self.view_yaw,
        )
        self.baseline_cost = self._path_cost(controller)

        event = controller.last_event
        for obj_type in BLOCKER_TYPES:
            for obj in find_objects(event, object_type=obj_type):
                if obj.get("moveable") or obj.get("pickupable"):
                    self.blockers.append(obj)
        # place the largest object dead-centre first so MoveAhead is blocked,
        # then fill widely-spaced side/back slots with smaller objects
        self.blockers.sort(key=lambda o: float(o.get("mass", 1.0) or 1.0), reverse=True)
        self.slots = [
            (0.5, 0.0),
            (0.72, 0.5), (0.72, -0.5),
            (0.98, 0.25), (0.98, -0.25),
            (0.72, 0.82), (0.72, -0.82),
            (1.02, 0.0), (1.2, 0.0),
        ]
        self.aim_at_pile(controller)
        return {
            "viewpoint": self.viewpoint,
            "view_yaw": self.view_yaw,
            "baseline_path_cost": self.baseline_cost,
            "num_candidate_blockers": len(self.blockers),
        }

    def tick(self, controller, step: int) -> dict[str, Any]:
        cfg = self.config
        place_interval = max(1, round(1.0 / max(cfg.growth_rate, 1e-3)))
        placed_now = None

        should_place = (
            step >= cfg.onset_step
            and (step - cfg.onset_step) % place_interval == 0
        )
        if should_place:
            remaining = self._remaining_blockers(controller)
            if remaining:
                blocker = remaining[0]
                yaw_rad = math.radians(self.view_yaw)
                for slot_idx, (fwd, lateral) in enumerate(self.slots):
                    if slot_idx in self.used_slots:
                        continue
                    target = {
                        "x": self.viewpoint["x"] + math.sin(yaw_rad) * fwd
                        + math.cos(yaw_rad) * lateral,
                        "y": float(blocker["position"]["y"]) + 0.05,
                        "z": self.viewpoint["z"] + math.cos(yaw_rad) * fwd
                        - math.sin(yaw_rad) * lateral,
                    }
                    res = controller.step(
                        action="PlaceObjectAtPoint",
                        objectId=blocker["objectId"],
                        position=target,
                    )
                    if res.metadata.get("lastActionSuccess", False):
                        self.used_slots.add(slot_idx)
                        self.placed_count += 1
                        self.placed_poses.append(
                            {"objectId": blocker["objectId"], "position": target}
                        )
                        placed_now = {"objectType": blocker["objectType"], "position": target}
                        break

        cost = self._path_cost(controller)
        move_ok = self._moveahead_ok(controller)
        # re-aim the FPV at the accumulation spot for the captured frames
        self.aim_at_pile(controller)

        prev_state = self.edge_state
        if not move_ok:
            self.edge_state = "blocked"
        elif (
            self.baseline_cost
            and cost is not None
            and cost >= self.baseline_cost * cfg.constrained_cost_ratio
        ):
            self.edge_state = "constrained"
        else:
            self.edge_state = "open"

        return {
            "step": step,
            "placed_count": self.placed_count,
            "placed_now": placed_now,
            "path_cost": None if cost is None else round(cost, 4),
            "moveahead_ok": move_ok,
            "edge_state": self.edge_state,
            "edge_transition": None if prev_state == self.edge_state else f"{prev_state}->{self.edge_state}",
        }

    def finalize(self, controller) -> dict[str, Any]:
        final_ok = self._moveahead_ok(controller)
        return {
            "baseline_path_cost": self.baseline_cost,
            "final_edge_state": self.edge_state,
            "objects_placed": self.placed_count,
            "final_moveahead_ok": final_ok,
            "passage_blocked": not final_ok,
            "feasibility": {
                "can_render": True,
                "can_alter_simulator_state": True,
                "robot_can_sense_consequence": True,
                "changes_planning_or_task_success": not final_ok,
            },
            "unity_side_code_required": False,
        }


HAZARD_CLASSES = {
    "smoke": SmokeFireHazard,
    "earthquake": EarthquakeHazard,
    "obstruction": ProgressiveObstructionHazard,
}


def build_hazard(name: str, config: HazardConfig):
    if name not in HAZARD_CLASSES:
        raise ValueError(f"Unknown hazard '{name}'. Options: {list(HAZARD_CLASSES)}")
    return HAZARD_CLASSES[name](config)
