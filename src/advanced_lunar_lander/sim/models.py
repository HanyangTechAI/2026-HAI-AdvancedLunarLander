"""Shared configuration and runtime state models for the simulator.

These dataclasses separate three kinds of information:

- author-edited scenario configuration
- runtime body and ship state
- per-step result and contact summaries
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import tau
from pathlib import Path

import numpy as np


def wrap_angle(angle: float) -> float:
    """Normalize an angle to the interval [-pi, pi)."""
    return ((angle + np.pi) % tau) - np.pi


@dataclass(slots=True)
class BodyConfig:
    """Static parameters for a celestial body."""

    name: str
    kind: str
    radius: float
    gravity_parameter: float
    orbit_radius: float
    orbit_period: float
    phase: float | None
    color: tuple[int, int, int]
    landing_pad_angle: float
    landing_pad_half_angle: float
    safe_landing_speed: float
    safe_landing_tilt: float
    safe_angular_speed: float


@dataclass(slots=True)
class ShipConfig:
    """Static parameters for the ship and its thruster model."""

    radius: float
    dry_mass: float
    hull_integrity: float
    leg_integrity: float
    fuel_capacity: float
    fuel_burn_rate: float
    main_thruster_force: float
    lateral_thruster_force: float
    offset_thruster_force: float
    offset_thruster_torque: float
    angular_thruster_torque: float
    rotation_control_mode: str
    constant_rotation_speed: float
    leg_joint_lower_angle: float
    leg_joint_upper_angle: float
    leg_joint_motor_speed: float
    leg_joint_max_torque: float
    leg_joint_damping: float
    linear_damping: float
    angular_damping: float
    initial_altitude: float
    initial_surface_offset: float
    initial_angle_offset: float
    initial_relative_velocity: tuple[float, float]
    color: tuple[int, int, int]


@dataclass(slots=True)
class MissionConfig:
    """High-level task definition used by the environment and game."""

    source_planet: str
    target_planet: str


@dataclass(slots=True)
class RulesConfig:
    """Scenario-level runtime rules that control reset and termination behavior."""

    randomize_planet_phases_on_reset: bool = False
    terminate_on_success: bool = True
    terminate_on_wrong_body_landing: bool = True
    terminate_on_hull_failure: bool = True
    terminate_on_escape: bool = True
    terminate_on_timeout: bool = True
    damage_enabled: bool = True
    landing_hold_time: float = 0.5


@dataclass(slots=True)
class ScenarioConfig:
    """Complete editable scenario definition for one experiment setup."""

    name: str
    time_step: float
    max_episode_steps: int
    world_boundary: float
    mission: MissionConfig
    rules: RulesConfig
    sun: BodyConfig | None
    planets: list[BodyConfig]
    ship: ShipConfig
    source_path: Path | None = None

    def all_bodies(self) -> list[BodyConfig]:
        """Return every celestial body included in the current scenario."""
        return ([self.sun] if self.sun is not None else []) + self.planets

    def get_body(self, name: str) -> BodyConfig:
        """Look up a body by name from the current scenario definition."""
        for body in self.all_bodies():
            if body.name == name:
                return body
        raise KeyError(f"Unknown body: {name}")

    def clone(self) -> "ScenarioConfig":
        """Deep-clone the scenario so runtime mutation does not affect the source."""
        return replace(
            self,
            planets=[replace(planet) for planet in self.planets],
            ship=replace(self.ship),
            rules=replace(self.rules),
            sun=replace(self.sun) if self.sun is not None else None,
            mission=replace(self.mission),
        )


@dataclass(slots=True)
class BodyState:
    """Runtime position and velocity of a celestial body."""

    config: BodyConfig
    position: np.ndarray
    velocity: np.ndarray

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def kind(self) -> str:
        return self.config.kind


@dataclass(slots=True)
class ShipState:
    """Runtime state of the controllable spacecraft.

    This is the main state bundle used by both the pygame UI and the Gymnasium
    environment. The user-requested fields `rotation_direction`,
    `leg_contacts`, and `fuel` all live here.
    """

    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    angle: float
    angular_velocity: float
    angular_acceleration: float
    rotation_direction: float
    local_velocity: np.ndarray
    local_acceleration: np.ndarray
    leg_contacts: np.ndarray
    leg_angles: np.ndarray
    leg_angular_velocities: np.ndarray
    leg_health: np.ndarray
    legs_attached: np.ndarray
    fuel: float
    current_mass: float
    hull_health: float
    last_action: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))


@dataclass(slots=True)
class ContactReport:
    """Summary of a ship-to-body contact event for one physics step."""

    body_name: str
    relative_speed: float
    angular_speed: float
    tilt_error: float
    within_pad: bool
    safe_speed: bool
    safe_tilt: bool
    safe_spin: bool
    landed: bool
    hull_contact: bool
    stable_time: float


@dataclass(slots=True)
class StepResult:
    """Simulation output bundle returned by `reset()` and `step()`."""

    ship: ShipState
    bodies: list[BodyState]
    target_body: BodyState
    contact: ContactReport | None
    terminated: bool
    truncated: bool
    success: bool
    status: str
    reason: str | None
    step_count: int
    elapsed_time: float
