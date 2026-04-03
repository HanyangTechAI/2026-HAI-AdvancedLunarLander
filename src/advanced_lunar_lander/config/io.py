"""Read and write scenario configuration files.

The project keeps scenario tuning in TOML so that non-programmers can still
modify parameters such as orbit radius, body gravity strength, safe landing
speed, or ship thrust without changing Python code.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from advanced_lunar_lander.sim.models import BodyConfig, MissionConfig, ScenarioConfig, ShipConfig


def _parse_body(data: dict[str, object], legacy_gravity_scale: float | None = None) -> BodyConfig:
    """Convert a raw TOML body section into a typed `BodyConfig`.

    Preferred input uses `gravity_parameter`.
    Older configs that still store `mass` can be loaded when a legacy global
    gravity scale is available.
    """
    if "gravity_parameter" in data:
        gravity_parameter = float(data["gravity_parameter"])
    elif "mass" in data:
        gravity_parameter = float(data["mass"]) * float(legacy_gravity_scale or 1.0)
    else:
        raise KeyError("Body config requires `gravity_parameter`")
    return BodyConfig(
        name=str(data["name"]),
        kind=str(data.get("kind", "planet")),
        radius=float(data["radius"]),
        gravity_parameter=gravity_parameter,
        orbit_radius=float(data.get("orbit_radius", 0.0)),
        orbit_period=float(data.get("orbit_period", 1.0)),
        phase=float(data.get("phase", 0.0)),
        color=tuple(int(c) for c in data.get("color", (255, 255, 255))),
        landing_pad_angle=float(data.get("landing_pad_angle", 0.0)),
        landing_pad_half_angle=float(data.get("landing_pad_half_angle", 0.0)),
        safe_landing_speed=float(data.get("safe_landing_speed", 0.0)),
        safe_landing_tilt=float(data.get("safe_landing_tilt", 0.0)),
        safe_angular_speed=float(data.get("safe_angular_speed", 0.0)),
    )


def load_scenario(path: str | Path) -> ScenarioConfig:
    """Load a TOML scenario file into a structured scenario object."""
    file_path = Path(path)
    raw = tomllib.loads(file_path.read_text(encoding="utf-8"))
    legacy_gravity_scale = float(raw["gravitational_constant"]) if "gravitational_constant" in raw else None

    sun = _parse_body(dict(raw["sun"]), legacy_gravity_scale) if "sun" in raw else None
    planets = [_parse_body(dict(item), legacy_gravity_scale) for item in raw.get("planets", [])]
    if not planets:
        raise ValueError("Scenario must define at least one [[planets]] entry.")
    ship_raw = dict(raw["ship"])
    mission_raw = dict(raw["mission"])

    ship = ShipConfig(
        radius=float(ship_raw["radius"]),
        dry_mass=float(ship_raw["dry_mass"]),
        fuel_capacity=float(ship_raw["fuel_capacity"]),
        fuel_burn_rate=float(ship_raw["fuel_burn_rate"]),
        main_thruster_force=float(ship_raw["main_thruster_force"]),
        lateral_thruster_force=float(ship_raw["lateral_thruster_force"]),
        offset_thruster_force=float(ship_raw["offset_thruster_force"]),
        offset_thruster_torque=float(ship_raw["offset_thruster_torque"]),
        angular_thruster_torque=float(ship_raw["angular_thruster_torque"]),
        linear_damping=float(ship_raw.get("linear_damping", 0.0)),
        angular_damping=float(ship_raw.get("angular_damping", 0.0)),
        initial_altitude=float(ship_raw.get("initial_altitude", 0.0)),
        initial_surface_offset=float(ship_raw.get("initial_surface_offset", 0.0)),
        initial_angle_offset=float(ship_raw.get("initial_angle_offset", 0.0)),
        initial_relative_velocity=tuple(float(v) for v in ship_raw.get("initial_relative_velocity", (0.0, 0.0))),
        color=tuple(int(c) for c in ship_raw.get("color", (240, 240, 240))),
    )

    mission = MissionConfig(
        source_planet=str(mission_raw["source_planet"]),
        target_planet=str(mission_raw["target_planet"]),
    )

    return ScenarioConfig(
        name=str(raw.get("name", "Untitled Scenario")),
        time_step=float(raw.get("time_step", 1.0 / 60.0)),
        max_episode_steps=int(raw.get("max_episode_steps", 3600)),
        world_boundary=float(raw.get("world_boundary", 3000.0)),
        mission=mission,
        sun=sun,
        planets=planets,
        ship=ship,
        source_path=file_path,
    )


def save_scenario(scenario: ScenarioConfig, path: str | Path) -> None:
    """Persist the current scenario back to TOML for later reuse."""
    file_path = Path(path)
    lines: list[str] = [
        f'name = "{scenario.name}"',
        f"time_step = {scenario.time_step}",
        f"max_episode_steps = {scenario.max_episode_steps}",
        f"world_boundary = {scenario.world_boundary}",
        "",
        "[mission]",
        f'source_planet = "{scenario.mission.source_planet}"',
        f'target_planet = "{scenario.mission.target_planet}"',
    ]
    if scenario.sun is not None:
        lines.extend(["", "[sun]"])
        lines.extend(_body_to_toml(scenario.sun))
    lines.extend(["", "[ship]"])
    lines.extend(_ship_to_toml(scenario.ship))

    for planet in scenario.planets:
        lines.extend(["", "[[planets]]"])
        lines.extend(_body_to_toml(planet))

    file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _body_to_toml(body: BodyConfig) -> list[str]:
    """Serialize a body config into TOML assignment lines."""
    return [
        f'name = "{body.name}"',
        f'kind = "{body.kind}"',
        f"radius = {body.radius}",
        f"gravity_parameter = {body.gravity_parameter}",
        f"orbit_radius = {body.orbit_radius}",
        f"orbit_period = {body.orbit_period}",
        f"phase = {body.phase}",
        f"color = [{body.color[0]}, {body.color[1]}, {body.color[2]}]",
        f"landing_pad_angle = {body.landing_pad_angle}",
        f"landing_pad_half_angle = {body.landing_pad_half_angle}",
        f"safe_landing_speed = {body.safe_landing_speed}",
        f"safe_landing_tilt = {body.safe_landing_tilt}",
        f"safe_angular_speed = {body.safe_angular_speed}",
    ]


def _ship_to_toml(ship: ShipConfig) -> list[str]:
    """Serialize a ship config into TOML assignment lines."""
    return [
        f"radius = {ship.radius}",
        f"dry_mass = {ship.dry_mass}",
        f"fuel_capacity = {ship.fuel_capacity}",
        f"fuel_burn_rate = {ship.fuel_burn_rate}",
        f"main_thruster_force = {ship.main_thruster_force}",
        f"lateral_thruster_force = {ship.lateral_thruster_force}",
        f"offset_thruster_force = {ship.offset_thruster_force}",
        f"offset_thruster_torque = {ship.offset_thruster_torque}",
        f"angular_thruster_torque = {ship.angular_thruster_torque}",
        f"linear_damping = {ship.linear_damping}",
        f"angular_damping = {ship.angular_damping}",
        f"initial_altitude = {ship.initial_altitude}",
        f"initial_surface_offset = {ship.initial_surface_offset}",
        f"initial_angle_offset = {ship.initial_angle_offset}",
        f"initial_relative_velocity = [{ship.initial_relative_velocity[0]}, {ship.initial_relative_velocity[1]}]",
        f"color = [{ship.color[0]}, {ship.color[1]}, {ship.color[2]}]",
    ]
