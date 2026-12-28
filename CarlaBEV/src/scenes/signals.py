"""Load CARLA-exported traffic lights and link them to the canonical lane graph."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path

from CarlaBEV.envs.utils import asset_path
from CarlaBEV.src.actors.traffic_light import SignalCycle, TrafficLight
from CarlaBEV.src.planning.lane_graph import EXCLUDED_ROAD_IDS_BY_TOWN
from CarlaBEV.src.units import DEFAULT_UNIT_CONTRACT, UnitContract


@dataclass(frozen=True)
class SignalStopSpec:
    """Single lane stop line controlled by a CARLA traffic light."""

    light_id: str
    group_id: str
    junction_id: str
    lane: str
    road_id: int
    lane_id: int
    sim_x_m: float
    sim_y_m: float
    width_m: float
    orientation: str
    controls_heading: str | None
    heading_rad: float
    green_s: float
    yellow_s: float
    red_s: float
    period_s: float
    phase_offset_s: float
    affected_lanes: tuple[str, ...]


@dataclass(frozen=True)
class SignalGroupSpec:
    """Coordinated junction signal group."""

    group_id: str
    junction_id: str
    cycle_period_s: float
    light_ids: tuple[str, ...]


@dataclass(frozen=True)
class MapSignalData:
    """Immutable signal catalogue for one town, indexed by lane and junction."""

    town: str
    groups: tuple[SignalGroupSpec, ...]
    stops: tuple[SignalStopSpec, ...]
    by_lane: dict[str, tuple[SignalStopSpec, ...]]
    by_junction: dict[str, tuple[SignalStopSpec, ...]]


def signals_asset_path(town_name: str = "Town01") -> Path:
    return Path(asset_path) / town_name / f"{town_name.lower()}-lights.json"


@lru_cache(maxsize=8)
def load_map_signals(town_name: str = "Town01") -> MapSignalData:
    """Parse and cache ``<town>-lights.json``."""
    path = signals_asset_path(town_name)
    raw = json.loads(path.read_text(encoding="utf-8"))

    groups: list[SignalGroupSpec] = []
    for entry in raw.get("groups", []):
        groups.append(
            SignalGroupSpec(
                group_id=str(entry["id"]),
                junction_id=str(entry["junction_id"]),
                cycle_period_s=float(entry["cycle_period_s"]),
                light_ids=tuple(str(x) for x in entry.get("light_ids", ())),
            )
        )

    stops: list[SignalStopSpec] = []
    by_lane_mut: dict[str, list[SignalStopSpec]] = {}
    by_junction_mut: dict[str, list[SignalStopSpec]] = {}
    for light in raw.get("lights", []):
        cycle = light["cycle"]
        green_s = float(cycle["green_s"])
        yellow_s = float(cycle["yellow_s"])
        red_s = float(cycle["effective_red_s"])
        period_s = float(cycle["period_s"])
        phase_offset_s = float(cycle["phase_offset_s"])
        affected = tuple(str(item["lane"]) for item in light.get("affected_lanes", ()))
        stop_wps = list(light.get("stop_waypoints", ()))
        multi = len(stop_wps) > 1
        excluded_roads = EXCLUDED_ROAD_IDS_BY_TOWN.get(town_name, frozenset())
        for wp in stop_wps:
            road_id = int(wp["road_id"])
            if road_id in excluded_roads:
                continue
            lane_key = str(wp["lane"])
            stop_id = f"{light['id']}@{lane_key}" if multi else str(light["id"])
            heading_rad = float(wp.get("heading_rad", 0.0))
            raw_heading = wp.get("controls_heading")
            controls_heading = None if raw_heading is None else str(raw_heading)
            raw_orientation = wp.get("orientation")
            if raw_orientation is None:
                orientation = (
                    "vertical"
                    if abs(math.cos(heading_rad)) >= abs(math.sin(heading_rad))
                    else "horizontal"
                )
            else:
                orientation = str(raw_orientation)
            spec = SignalStopSpec(
                light_id=stop_id,
                group_id=str(light["group_id"]),
                junction_id=str(light["junction_id"]),
                lane=lane_key,
                road_id=road_id,
                lane_id=int(wp["lane_id"]),
                sim_x_m=float(wp["sim_x"]),
                sim_y_m=float(wp["sim_y"]),
                width_m=float(wp.get("width_m", 4.0)),
                orientation=orientation,
                controls_heading=controls_heading,
                heading_rad=heading_rad,
                green_s=green_s,
                yellow_s=yellow_s,
                red_s=red_s,
                period_s=period_s,
                phase_offset_s=phase_offset_s,
                affected_lanes=affected,
            )
            stops.append(spec)
            by_lane_mut.setdefault(spec.lane, []).append(spec)
            by_junction_mut.setdefault(spec.junction_id, []).append(spec)

    return MapSignalData(
        town=str(raw.get("town", town_name)),
        groups=tuple(groups),
        stops=tuple(stops),
        by_lane={k: tuple(v) for k, v in by_lane_mut.items()},
        by_junction={k: tuple(v) for k, v in by_junction_mut.items()},
    )


def build_map_traffic_lights(
    town_name: str = "Town01",
    *,
    units: UnitContract | None = None,
    map_size: int | None = None,
    np_rng=None,
    group_phases_s: dict[str, float] | None = None,
) -> list[TrafficLight]:
    """Instantiate all town traffic lights with deterministic group phasing.

    For each signal group, one starting phase ``group_phase_s`` in
    ``[0, period_s)`` is drawn from ``np_rng`` (or read from
    ``group_phases_s``; ``0.0`` when both are omitted). Each member light gets
    ``offset_s = (group_phase_s - phase_offset_s) % period_s`` so CARLA's
    sequential green order ``p0 -> p1 -> p2`` and all-red clearance are
    preserved under :meth:`SignalCycle.state_at`.
    """
    active_units = DEFAULT_UNIT_CONTRACT if units is None else units
    metric = active_units.metric
    surface_size = int(metric.surface_size if map_size is None else map_size)
    data = load_map_signals(town_name)

    resolved_phases: dict[str, float] = {}
    for group in data.groups:
        if group_phases_s is not None and group.group_id in group_phases_s:
            phase_s = float(group_phases_s[group.group_id]) % group.cycle_period_s
        elif np_rng is not None:
            phase_s = float(np_rng.uniform(0.0, group.cycle_period_s))
        else:
            phase_s = 0.0
        resolved_phases[group.group_id] = phase_s

    lights: list[TrafficLight] = []
    for stop in data.stops:
        group_phase = resolved_phases.get(stop.group_id, 0.0)
        offset_s = (group_phase - stop.phase_offset_s) % stop.period_s
        cycle = SignalCycle(
            green_s=stop.green_s,
            yellow_s=stop.yellow_s,
            red_s=stop.red_s,
            offset_s=offset_s,
        )
        pos_x, pos_y = metric.meters_to_surface((stop.sim_x_m, stop.sim_y_m))
        length_px = max(2.0, metric.distance_meters_to_surface(stop.width_m))
        lights.append(
            TrafficLight(
                pos_x=float(pos_x),
                pos_y=float(pos_y),
                map_size=surface_size,
                orientation=stop.orientation,
                signal_state=cycle.state_at(0.0),
                length=length_px,
                units=active_units,
                controls_heading=stop.controls_heading,
                controls_yaw=(
                    None if stop.controls_heading is not None else stop.heading_rad
                ),
                cycle=cycle,
                light_id=stop.light_id,
                group_id=stop.group_id,
                junction_id=stop.junction_id,
                lane=stop.lane,
            )
        )
    return lights


def route_signal_junctions(
    graph, path_nodes, town_name: str = "Town01"
) -> tuple[str, ...]:
    """Ordered unique signalised junction IDs entered via a controlled lane on ``path_nodes``."""
    data = load_map_signals(town_name)
    seen: list[str] = []
    seen_set: set[str] = set()
    for node_id in path_nodes or ():
        node_data = graph.nodes[node_id]
        if node_data.get("node_kind") != "junction_entry":
            continue
        road_id = node_data.get("canonical_road_id")
        lane_id = node_data.get("canonical_lane_id")
        if road_id is None or lane_id is None:
            continue
        lane_key = f"{road_id}:{lane_id}"
        for stop in data.by_lane.get(lane_key, ()):
            jid = stop.junction_id
            if jid not in seen_set:
                seen_set.add(jid)
                seen.append(jid)
    return tuple(seen)
