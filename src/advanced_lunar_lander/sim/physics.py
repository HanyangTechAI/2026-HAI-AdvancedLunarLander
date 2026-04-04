"""Core physics loop for the Advanced Lunar Lander simulator.

This module keeps the "game rules" independent from pygame and Gymnasium.
Anything that updates orbital positions, computes gravity, integrates the ship
state, or decides whether a landing is safe belongs here.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, atan2, cos, sin, tau

import numpy as np

from advanced_lunar_lander.sim.models import BodyState, ContactReport, ScenarioConfig, ShipState, StepResult, wrap_angle

EPSILON = 1e-9
ANGULAR_REST_EPSILON = 0.06
ANGULAR_REST_ACCEL_EPSILON = 1e-6
POSITION_EPSILON = 1e-3
LEG_MASS_RATIO = 0.08
LEG_MOTOR_RESPONSE = 10.0
LEG_CONTACT_COMPRESSION_GAIN = 0.42
LEG_CONTACT_SPEED_GAIN = 0.06
LEG_ANGLE_EPSILON = 1e-4


@dataclass(slots=True)
class ContactSnapshot:
    """Internal contact snapshot used for collision response and landing checks."""

    body: BodyState
    hull_contact: bool
    hull_penetration: float
    leg_contacts: np.ndarray
    leg_penetrations: np.ndarray
    leg_normals: np.ndarray
    relative_velocity: np.ndarray
    relative_speed: float
    surface_normal: np.ndarray
    tilt_error: float
    within_pad: bool
    safe_speed: bool
    safe_tilt: bool
    safe_spin: bool


def _basis(angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the ship's local right and up basis vectors."""
    right = np.array([cos(angle), sin(angle)], dtype=np.float64)
    up = np.array([-sin(angle), cos(angle)], dtype=np.float64)
    return right, up


def _norm(vector: np.ndarray) -> float:
    """Compute a scalar Euclidean norm."""
    return float(np.linalg.norm(vector))


def _unit(vector: np.ndarray) -> np.ndarray:
    """Return a unit vector, or the zero vector if the input is degenerate."""
    length = _norm(vector)
    if length < EPSILON:
        return np.zeros(2, dtype=np.float64)
    return vector / length


def ship_hull_local_points(radius: float) -> list[np.ndarray]:
    """Return a simple AND-gate-like hull outline in ship-local coordinates."""
    local_points: list[np.ndarray] = [
        np.array([-0.9 * radius, -1.0 * radius], dtype=np.float64),
        np.array([-0.9 * radius, 0.12 * radius], dtype=np.float64),
    ]
    for angle in np.linspace(np.pi, 0.0, 16):
        local_points.append(
            np.array(
                [
                    0.9 * radius * cos(angle),
                    0.9 * radius * sin(angle) + 0.12 * radius,
                ],
                dtype=np.float64,
            )
        )
    local_points.extend(
        [
            np.array([0.9 * radius, 0.12 * radius], dtype=np.float64),
            np.array([0.9 * radius, -1.0 * radius], dtype=np.float64),
        ]
    )
    return local_points


def ship_leg_local_anchors(radius: float) -> list[np.ndarray]:
    """Return the hull attachment points for the two landing legs."""
    return [
        np.array([-0.9 * radius, -0.98 * radius], dtype=np.float64),
        np.array([0.9 * radius, -0.98 * radius], dtype=np.float64),
    ]


def ship_leg_half_extents(radius: float) -> np.ndarray:
    """Return LunarLander-style leg box half-extents scaled to the ship size."""
    scale = radius / 17.0
    return np.array([2.0 * scale, 8.0 * scale], dtype=np.float64)


def ship_leg_top_gap(radius: float) -> float:
    """Return the gap from hinge point to the top edge of the leg box."""
    scale = radius / 17.0
    return 10.0 * scale


def ship_leg_length(radius: float) -> float:
    """Return the hinge-to-foot distance of one landing leg."""
    half_extents = ship_leg_half_extents(radius)
    return ship_leg_top_gap(radius) + half_extents[1] * 2.0


def ship_default_leg_angle() -> float:
    """Return the default outward leg angle measured from straight-down."""
    return 0.9


def ship_leg_local_segments(radius: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the default, fully-extended leg center lines in ship-local coordinates."""
    anchors = ship_leg_local_anchors(radius)
    length = ship_leg_length(radius)
    angle = ship_default_leg_angle()
    segments: list[tuple[np.ndarray, np.ndarray]] = []
    for index, anchor in enumerate(anchors):
        side_sign = -1.0 if index == 0 else 1.0
        tip = anchor + np.array(
            [
                side_sign * sin(angle) * length,
                -cos(angle) * length,
            ],
            dtype=np.float64,
        )
        segments.append((anchor, tip))
    return segments


class SolarSystemSimulation:
    """Deterministic physics engine shared by the CLI, game, and RL wrapper."""

    def __init__(self, scenario: ScenarioConfig):
        """Store a private scenario copy and initialize the first episode."""
        self.scenario = scenario.clone()
        self.step_count = 0
        self.elapsed_time = 0.0
        self._status = "ready"
        self._reason: str | None = None
        self.ship: ShipState | None = None
        self.last_contact: ContactReport | None = None
        self._rng = np.random.default_rng()
        self._planet_phases: dict[str, float] = {}
        self._stable_body_name: str | None = None
        self._stable_contact_time = 0.0
        self._previous_contact_body: str | None = None
        self._previous_hull_contact = False
        self._previous_leg_contacts = np.zeros(2, dtype=bool)
        self._torque_angular_velocity = 0.0
        self.reset()

    @property
    def dt(self) -> float:
        """Expose the configured physics time step."""
        return self.scenario.time_step

    def clone(self) -> "SolarSystemSimulation":
        """Create a fresh simulation from the same scenario definition."""
        return SolarSystemSimulation(self.scenario)

    def set_seed(self, seed: int | None) -> None:
        """Set the RNG used for episode-level randomization such as planet phases."""
        self._rng = np.random.default_rng(seed)

    def current_mass(self) -> float:
        """Return the ship mass used by the game physics model."""
        return self.scenario.ship.dry_mass

    def body_states_at(self, time_value: float) -> list[BodyState]:
        """Evaluate every configured body state at an arbitrary simulation time."""
        states: list[BodyState] = []
        if self.scenario.sun is not None:
            states.append(
                BodyState(
                    config=self.scenario.sun,
                    position=np.zeros(2, dtype=np.float64),
                    velocity=np.zeros(2, dtype=np.float64),
                )
            )
        for body in self.scenario.planets:
            base_phase = self._planet_phases.get(body.name, body.phase if body.phase is not None else 0.0)
            angle = base_phase + (tau * time_value / max(body.orbit_period, EPSILON))
            angular_speed = tau / max(body.orbit_period, EPSILON)
            position = np.array(
                [body.orbit_radius * cos(angle), body.orbit_radius * sin(angle)],
                dtype=np.float64,
            )
            velocity = np.array(
                [
                    -body.orbit_radius * angular_speed * sin(angle),
                    body.orbit_radius * angular_speed * cos(angle),
                ],
                dtype=np.float64,
            )
            states.append(BodyState(config=body, position=position, velocity=velocity))
        return states

    def get_body_state(self, body_name: str, time_value: float | None = None) -> BodyState:
        """Convenience lookup for one body at the current or requested time."""
        reference_time = self.elapsed_time if time_value is None else time_value
        for body in self.body_states_at(reference_time):
            if body.name == body_name:
                return body
        raise KeyError(f"Unknown body state request: {body_name}")

    def reset(self) -> StepResult:
        """Start a fresh episode from the configured source planet."""
        self.step_count = 0
        self.elapsed_time = 0.0
        self._status = "running"
        self._reason = None
        self._sample_planet_phases()
        self._stable_body_name = None
        self._stable_contact_time = 0.0
        self._previous_contact_body = None
        self._previous_hull_contact = False
        self._previous_leg_contacts = np.zeros(2, dtype=bool)
        self._torque_angular_velocity = 0.0
        bodies = self.body_states_at(0.0)
        source_body = self._find_body_state(self.scenario.mission.source_planet, bodies)
        self.ship = self._spawn_ship(source_body)
        self._refresh_ship_derivatives(bodies, np.zeros(2, dtype=np.float64), 0.0)
        self.last_contact = self._evaluate_contact(bodies)
        return self._build_step_result(bodies, terminated=False, truncated=False, success=False)

    def step(self, action: np.ndarray | list[float] | tuple[float, ...]) -> StepResult:
        """Advance the ship by one time step under gravity and player action."""
        if self.ship is None:
            raise RuntimeError("Simulation must be reset before stepping.")

        clipped_action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        scaled_action, fuel_spent = self._consume_fuel(clipped_action)
        current_bodies = self.body_states_at(self.elapsed_time)

        gravity_acceleration = self._gravity_acceleration(current_bodies, self.ship.position)
        thrust_acceleration, angular_acceleration = self._thrust_acceleration(scaled_action)
        total_acceleration = gravity_acceleration + thrust_acceleration - self.scenario.ship.linear_damping * self.ship.velocity
        total_angular_acceleration = angular_acceleration

        self.ship.velocity = self.ship.velocity + total_acceleration * self.dt
        self.ship.position = self.ship.position + self.ship.velocity * self.dt
        self._torque_angular_velocity = self._torque_angular_velocity + total_angular_acceleration * self.dt
        if (
            abs(total_angular_acceleration) <= ANGULAR_REST_ACCEL_EPSILON
            and abs(self._torque_angular_velocity) <= ANGULAR_REST_EPSILON
        ):
            self._torque_angular_velocity = 0.0
        rotation_command_velocity = self._rotation_command_velocity(scaled_action)
        control_angular_acceleration = self._rotation_control_acceleration(rotation_command_velocity)
        self.ship.angular_velocity = self._torque_angular_velocity + rotation_command_velocity
        self.ship.angle = wrap_angle(self.ship.angle + self.ship.angular_velocity * self.dt)
        self._integrate_leg_joints()
        self.ship.fuel = max(0.0, self.ship.fuel - fuel_spent)
        self.ship.last_action = scaled_action

        self.elapsed_time += self.dt
        self.step_count += 1

        bodies = self.body_states_at(self.elapsed_time)
        snapshot = self._contact_snapshot(bodies)
        self._apply_contact_damage(snapshot)
        snapshot = self._contact_snapshot(bodies)
        self._resolve_contact(snapshot)
        self._sync_torque_angular_velocity(rotation_command_velocity)
        snapshot = self._contact_snapshot(bodies)
        contact = self._evaluate_contact_from_snapshot(snapshot)
        self.last_contact = contact
        self._refresh_ship_derivatives(
            bodies,
            total_acceleration,
            total_angular_acceleration + control_angular_acceleration,
        )

        terminated = False
        truncated = False
        success = False

        if self.ship.hull_health <= 0.0:
            self._status = "crashed"
            self._reason = "Hull integrity depleted"
            if self.scenario.rules.terminate_on_hull_failure:
                terminated = True
        elif contact is not None:
            if contact.landed and contact.body_name == self.scenario.mission.target_planet:
                self._status = "landed" if self.scenario.rules.terminate_on_success else "landed_stable"
                self._reason = f"Stable landing on {contact.body_name}"
                if self.scenario.rules.terminate_on_success:
                    terminated = True
                    success = True
            elif contact.landed:
                self._status = (
                    "landed_wrong_body"
                    if self.scenario.rules.terminate_on_wrong_body_landing
                    else "landed_stable_wrong_body"
                )
                self._reason = f"Stable landing on non-target body {contact.body_name}"
                if self.scenario.rules.terminate_on_wrong_body_landing:
                    terminated = True
            elif contact.hull_contact:
                self._status = "contact"
                self._reason = f"Hull contact with {contact.body_name}"
        if _norm(self.ship.position) > self.scenario.world_boundary:
            self._status = "escaped"
            self._reason = "Ship left the configured world boundary"
            if self.scenario.rules.terminate_on_escape:
                terminated = True
        if (
            self.scenario.max_episode_steps > 0
            and self.step_count >= self.scenario.max_episode_steps
            and not terminated
            and self.scenario.rules.terminate_on_timeout
        ):
            truncated = True
            self._status = "timeout"
            self._reason = "Episode reached max_episode_steps"

        return self._build_step_result(
            bodies,
            terminated=terminated,
            truncated=truncated,
            success=success,
        )

    def surface_distance_to(self, body: BodyState, position: np.ndarray | None = None) -> float:
        """Return the ship-to-body separation measured from surface to surface."""
        ship_position = self.ship.position if position is None else position
        return _norm(ship_position - body.position) - body.config.radius - self.scenario.ship.radius

    def ship_vertices(self) -> np.ndarray:
        """Return the current hull outline in world coordinates."""
        if self.ship is None:
            raise RuntimeError("Simulation must be reset before requesting geometry.")
        right, up = _basis(self.ship.angle)
        return np.vstack(
            [
                self.ship.position + right * point[0] + up * point[1]
                for point in ship_hull_local_points(self.scenario.ship.radius)
            ]
        )

    def leg_segments(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return the two leg center lines used for debug and contact helpers."""
        if self.ship is None:
            raise RuntimeError("Simulation must be reset before requesting geometry.")
        segments: list[tuple[np.ndarray, np.ndarray]] = []
        for index in range(2):
            anchor, _, axis, _, half_extents = self._leg_geometry(index)
            foot_center = anchor + axis * (ship_leg_top_gap(self.scenario.ship.radius) + half_extents[1] * 2.0)
            segments.append((anchor, foot_center))
        return segments

    def leg_polygons(self) -> list[np.ndarray]:
        """Return the four-corner polygon for each landing leg."""
        if self.ship is None:
            raise RuntimeError("Simulation must be reset before requesting geometry.")
        polygons: list[np.ndarray] = []
        for index in range(2):
            _, center, axis, side, half_extents = self._leg_geometry(index)
            hx, hy = half_extents
            polygons.append(
                np.vstack(
                    [
                        center - side * hx - axis * hy,
                        center + side * hx - axis * hy,
                        center + side * hx + axis * hy,
                        center - side * hx + axis * hy,
                    ]
                )
            )
        return polygons

    def _build_step_result(
        self,
        bodies: list[BodyState],
        terminated: bool,
        truncated: bool,
        success: bool,
    ) -> StepResult:
        """Package the latest simulation state into a reusable result object."""
        if self.ship is None:
            raise RuntimeError("Simulation must be reset before building a result.")
        return StepResult(
            ship=self.ship,
            bodies=bodies,
            target_body=self._find_body_state(self.scenario.mission.target_planet, bodies),
            contact=self.last_contact,
            terminated=terminated,
            truncated=truncated,
            success=success,
            status=self._status,
            reason=self._reason,
            step_count=self.step_count,
            elapsed_time=self.elapsed_time,
        )

    def _spawn_ship(self, source_body: BodyState) -> ShipState:
        """Place the ship just above the source planet's landing pad region."""
        source_normal_angle = source_body.config.landing_pad_angle + self.scenario.ship.initial_surface_offset
        source_normal = np.array([cos(source_normal_angle), sin(source_normal_angle)], dtype=np.float64)
        spawn_distance = (
            source_body.config.radius
            + self.scenario.ship.radius
            + self.scenario.ship.initial_altitude
        )
        position = source_body.position + source_normal * spawn_distance
        velocity = source_body.velocity + np.array(self.scenario.ship.initial_relative_velocity, dtype=np.float64)
        angle = wrap_angle(source_normal_angle - np.pi / 2.0 + self.scenario.ship.initial_angle_offset)
        return ShipState(
            position=position,
            velocity=velocity,
            acceleration=np.zeros(2, dtype=np.float64),
            angle=angle,
            angular_velocity=0.0,
            angular_acceleration=0.0,
            rotation_direction=0.0,
            local_velocity=np.zeros(2, dtype=np.float64),
            local_acceleration=np.zeros(2, dtype=np.float64),
            leg_contacts=np.zeros(2, dtype=np.float64),
            leg_angles=np.full(2, self.scenario.ship.leg_joint_upper_angle, dtype=np.float64),
            leg_angular_velocities=np.zeros(2, dtype=np.float64),
            leg_health=np.full(2, self.scenario.ship.leg_integrity, dtype=np.float64),
            legs_attached=np.ones(2, dtype=np.float64),
            fuel=self.scenario.ship.fuel_capacity,
            current_mass=self.scenario.ship.dry_mass,
            hull_health=self.scenario.ship.hull_integrity,
        )

    def _consume_fuel(self, action: np.ndarray) -> tuple[np.ndarray, float]:
        """Scale action to available fuel and report the amount spent this step."""
        if self.ship is None:
            return action, 0.0
        demand = (
            abs(action[0]) * 1.0
            + abs(action[1]) * 0.65
            + abs(action[2]) * 0.85
            + abs(action[3]) * 0.55
        )
        requested_fuel = self.scenario.ship.fuel_burn_rate * demand * self.dt
        if requested_fuel <= EPSILON or self.ship.fuel <= EPSILON:
            return np.zeros_like(action), 0.0
        if requested_fuel <= self.ship.fuel:
            return action, requested_fuel
        scale = self.ship.fuel / requested_fuel
        return action * scale, self.ship.fuel

    def _gravity_acceleration(self, bodies: list[BodyState], position: np.ndarray) -> np.ndarray:
        """Sum gravitational acceleration contributions from all celestial bodies."""
        total = np.zeros(2, dtype=np.float64)
        for body in bodies:
            offset = body.position - position
            distance = _norm(offset)
            if distance < EPSILON:
                continue
            softened_distance = max(distance, body.config.radius * 0.8)
            total += (
                body.config.gravity_parameter
                / (softened_distance * softened_distance)
            ) * (offset / softened_distance)
        return total

    def _thrust_acceleration(self, action: np.ndarray) -> tuple[np.ndarray, float]:
        """Convert the 4D control vector into linear and angular acceleration."""
        if self.ship is None:
            return np.zeros(2, dtype=np.float64), 0.0
        mass = max(self.current_mass(), EPSILON)
        inertia = 0.5 * mass * self.scenario.ship.radius * self.scenario.ship.radius
        right, up = _basis(self.ship.angle)
        total_force = (
            up * action[0] * self.scenario.ship.main_thruster_force
            + right * action[1] * self.scenario.ship.lateral_thruster_force
            - right * action[2] * self.scenario.ship.offset_thruster_force
        )
        total_torque = action[2] * self.scenario.ship.offset_thruster_torque
        if self.scenario.ship.rotation_control_mode == "torque":
            total_torque += action[3] * self.scenario.ship.angular_thruster_torque
        return total_force / mass, total_torque / max(inertia, EPSILON)

    def _rotation_command_velocity(self, action: np.ndarray) -> float:
        """Return the direct angular velocity contribution from Q/E in constant mode."""
        if self.scenario.ship.rotation_control_mode != "constant":
            return 0.0
        if abs(action[3]) <= 0.05:
            return 0.0
        return float(action[3] * self.scenario.ship.constant_rotation_speed)

    def _rotation_control_acceleration(self, rotation_command_velocity: float) -> float:
        """Approximate angular acceleration introduced by direct rotation-speed control."""
        if self.scenario.ship.rotation_control_mode != "constant":
            return 0.0
        return (rotation_command_velocity - self.ship.angular_velocity) / max(self.dt, EPSILON)

    def _sync_torque_angular_velocity(self, rotation_command_velocity: float) -> None:
        """Keep the hidden torque-driven spin separate from direct constant-spin control."""
        if self.ship is None:
            return
        self._torque_angular_velocity = self.ship.angular_velocity - rotation_command_velocity

    def _integrate_leg_joints(self) -> None:
        """Advance the LunarLander-style leg joints toward their extended angle."""
        if self.ship is None:
            return
        config = self.scenario.ship
        max_acceleration = config.leg_joint_max_torque / max(self._leg_inertia(), EPSILON)
        for index in range(2):
            if self.ship.legs_attached[index] <= 0.5:
                self.ship.leg_angular_velocities[index] = 0.0
                continue
            desired_speed = (
                config.leg_joint_motor_speed
                if self.ship.leg_angles[index] < config.leg_joint_upper_angle - LEG_ANGLE_EPSILON
                else 0.0
            )
            angular_acceleration = (desired_speed - self.ship.leg_angular_velocities[index]) * LEG_MOTOR_RESPONSE
            angular_acceleration -= config.leg_joint_damping * self.ship.leg_angular_velocities[index]
            angular_acceleration = float(np.clip(angular_acceleration, -max_acceleration, max_acceleration))
            self.ship.leg_angular_velocities[index] += angular_acceleration * self.dt
            self.ship.leg_angles[index] += self.ship.leg_angular_velocities[index] * self.dt
            self._clamp_leg_joint(index)

    def _contact_snapshot(self, bodies: list[BodyState]) -> ContactSnapshot | None:
        """Build the current contact snapshot against the nearest intersecting body."""
        if self.ship is None:
            return None

        closest_body: BodyState | None = None
        closest_penetration = -np.inf
        chosen_leg_contacts = np.zeros(2, dtype=np.float64)
        chosen_leg_penetrations = np.zeros(2, dtype=np.float64)
        chosen_leg_normals = np.zeros((2, 2), dtype=np.float64)
        chosen_hull_penetration = 0.0

        for body in bodies:
            ship_distance = _norm(self.ship.position - body.position)
            hull_penetration = body.config.radius + self.scenario.ship.radius - ship_distance
            leg_penetrations = np.zeros(2, dtype=np.float64)
            leg_normals = np.zeros((2, 2), dtype=np.float64)
            for index in range(2):
                penetration, normal = self._leg_circle_penetration(body, index)
                leg_penetrations[index] = penetration
                leg_normals[index] = normal
            leg_contacts = np.array(
                [
                    float(leg_penetrations[0] > 0.0),
                    float(leg_penetrations[1] > 0.0),
                ],
                dtype=np.float64,
            )
            combined_penetration = max(hull_penetration, float(np.max(leg_penetrations)))
            if combined_penetration > closest_penetration and (hull_penetration > 0.0 or leg_contacts.sum() > 0.0):
                closest_penetration = combined_penetration
                closest_body = body
                chosen_leg_contacts = leg_contacts
                chosen_leg_penetrations = leg_penetrations
                chosen_leg_normals = leg_normals
                chosen_hull_penetration = max(0.0, hull_penetration)

        if closest_body is None:
            self.ship.leg_contacts = np.zeros(2, dtype=np.float64)
            return None

        relative_velocity = self.ship.velocity - closest_body.velocity
        relative_speed = _norm(relative_velocity)
        ship_up = _basis(self.ship.angle)[1]
        if chosen_leg_contacts.sum() > 0.0:
            surface_normal = _unit(np.sum(chosen_leg_normals[chosen_leg_contacts > 0.0], axis=0))
        else:
            surface_normal = _unit(self.ship.position - closest_body.position)
        dot_value = float(np.clip(np.dot(ship_up, surface_normal), -1.0, 1.0))
        tilt_error = acos(dot_value)
        surface_angle = atan2(surface_normal[1], surface_normal[0])
        within_pad = (
            closest_body.kind == "planet"
            and abs(wrap_angle(surface_angle - closest_body.config.landing_pad_angle))
            <= closest_body.config.landing_pad_half_angle
        )
        safe_speed = relative_speed <= closest_body.config.safe_landing_speed
        safe_tilt = tilt_error <= closest_body.config.safe_landing_tilt
        safe_spin = abs(self.ship.angular_velocity) <= closest_body.config.safe_angular_speed
        self.ship.leg_contacts = chosen_leg_contacts
        return ContactSnapshot(
            body=closest_body,
            hull_contact=chosen_hull_penetration > 0.0,
            hull_penetration=chosen_hull_penetration,
            leg_contacts=chosen_leg_contacts,
            leg_penetrations=chosen_leg_penetrations,
            leg_normals=chosen_leg_normals,
            relative_velocity=relative_velocity,
            relative_speed=relative_speed,
            surface_normal=surface_normal,
            tilt_error=tilt_error,
            within_pad=within_pad,
            safe_speed=safe_speed,
            safe_tilt=safe_tilt,
            safe_spin=safe_spin,
        )

    def _evaluate_contact(self, bodies: list[BodyState]) -> ContactReport | None:
        """Public contact summary builder used by reset and external callers."""
        return self._evaluate_contact_from_snapshot(self._contact_snapshot(bodies))

    def _evaluate_contact_from_snapshot(self, snapshot: ContactSnapshot | None) -> ContactReport | None:
        """Convert the internal contact snapshot into the exported contact report."""
        if snapshot is None:
            self._stable_body_name = None
            self._stable_contact_time = 0.0
            return None

        attached_leg_count = int(np.count_nonzero(self.ship.legs_attached > 0.5))
        supporting_leg_count = int(
            np.count_nonzero((snapshot.leg_contacts > 0.5) & (self.ship.legs_attached > 0.5))
        )
        can_settle = (
            snapshot.body.kind == "planet"
            and snapshot.within_pad
            and snapshot.safe_speed
            and snapshot.safe_tilt
            and snapshot.safe_spin
            and attached_leg_count > 0
            and supporting_leg_count >= attached_leg_count
        )
        if can_settle and snapshot.body.name == self._stable_body_name:
            self._stable_contact_time += self.dt
        elif can_settle:
            self._stable_body_name = snapshot.body.name
            self._stable_contact_time = self.dt
        else:
            self._stable_body_name = None
            self._stable_contact_time = 0.0

        landed = can_settle and self._stable_contact_time >= self.scenario.rules.landing_hold_time
        return ContactReport(
            body_name=snapshot.body.name,
            relative_speed=snapshot.relative_speed,
            angular_speed=abs(self.ship.angular_velocity),
            tilt_error=snapshot.tilt_error,
            within_pad=snapshot.within_pad,
            safe_speed=snapshot.safe_speed,
            safe_tilt=snapshot.safe_tilt,
            safe_spin=snapshot.safe_spin,
            landed=landed,
            hull_contact=snapshot.hull_contact,
            stable_time=self._stable_contact_time,
        )

    def _resolve_contact(self, snapshot: ContactSnapshot | None) -> None:
        """Apply a soft collision response so contacts can settle instead of ending immediately."""
        if self.ship is None or snapshot is None:
            return

        normal = snapshot.surface_normal
        relative_velocity = self.ship.velocity - snapshot.body.velocity
        inward_speed = float(np.dot(relative_velocity, normal))
        tangential = relative_velocity - normal * inward_speed
        clamped_normal = normal * max(0.0, inward_speed)
        contact_damping = 0.78 if snapshot.leg_contacts.sum() >= 1.0 else 0.9
        self.ship.velocity = snapshot.body.velocity + clamped_normal + tangential * contact_damping

        correction = max(snapshot.hull_penetration, float(np.max(snapshot.leg_penetrations)))
        if correction > 0.0:
            self.ship.position = self.ship.position + normal * (correction + POSITION_EPSILON)

        self._compress_leg_joints(snapshot)

        if snapshot.hull_contact:
            self.ship.angular_velocity *= 0.72
        elif snapshot.leg_contacts.sum() >= 1.0:
            self.ship.angular_velocity *= 0.58 if snapshot.leg_contacts.sum() >= 2.0 else 0.82

    def _apply_contact_damage(self, snapshot: ContactSnapshot | None) -> None:
        """Reduce hull integrity only when a new hull impact begins."""
        if self.ship is None or snapshot is None:
            self._previous_contact_body = None
            self._previous_hull_contact = False
            self._previous_leg_contacts = np.zeros(2, dtype=bool)
            return
        if not self.scenario.rules.damage_enabled:
            self._remember_contact(snapshot)
            return

        current_body_name = snapshot.body.name
        new_hull_hit = snapshot.hull_contact and (
            self._previous_contact_body != current_body_name or not self._previous_hull_contact
        )
        if new_hull_hit:
            impact_speed = max(0.0, -float(np.dot(snapshot.relative_velocity, snapshot.surface_normal)))
            impact_energy = 0.5 * self.current_mass() * impact_speed * impact_speed
            self.ship.hull_health = max(0.0, self.ship.hull_health - impact_energy)

        self._remember_contact(snapshot)

    def _remember_contact(self, snapshot: ContactSnapshot) -> None:
        """Store contact state to detect new impacts on the next frame."""
        self._previous_contact_body = snapshot.body.name
        self._previous_hull_contact = snapshot.hull_contact
        self._previous_leg_contacts = snapshot.leg_contacts.astype(bool)

    def _compress_leg_joints(self, snapshot: ContactSnapshot) -> None:
        """Let contacting legs fold inward before the motor extends them again."""
        if self.ship is None:
            return
        for index, leg_contact in enumerate(snapshot.leg_contacts):
            if leg_contact <= 0.0:
                continue
            compression = snapshot.leg_penetrations[index] / max(ship_leg_length(self.scenario.ship.radius), EPSILON)
            inward_angle_change = (
                compression * LEG_CONTACT_COMPRESSION_GAIN
                + self._leg_impact_speed(snapshot.body, index) * LEG_CONTACT_SPEED_GAIN
            )
            if inward_angle_change <= EPSILON:
                continue
            next_angle = max(
                self.scenario.ship.leg_joint_lower_angle,
                self.ship.leg_angles[index] - inward_angle_change,
            )
            angle_delta = next_angle - self.ship.leg_angles[index]
            self.ship.leg_angles[index] = next_angle
            self.ship.leg_angular_velocities[index] = min(
                self.ship.leg_angular_velocities[index],
                angle_delta / max(self.dt, EPSILON),
            )
            self._clamp_leg_joint(index)

    def _leg_inertia(self) -> float:
        """Approximate one leg as a box body hinged near the hull."""
        leg_mass = max(EPSILON, self.current_mass() * LEG_MASS_RATIO)
        width, height = ship_leg_half_extents(self.scenario.ship.radius) * 2.0
        return leg_mass * (width * width + height * height) / 12.0

    def _clamp_leg_joint(self, index: int) -> None:
        """Keep one leg angle inside the configured hinge limits."""
        if self.ship is None:
            return
        lower = self.scenario.ship.leg_joint_lower_angle
        upper = self.scenario.ship.leg_joint_upper_angle
        angle = float(np.clip(self.ship.leg_angles[index], lower, upper))
        if angle == lower and self.ship.leg_angular_velocities[index] < 0.0:
            self.ship.leg_angular_velocities[index] = 0.0
        if angle == upper and self.ship.leg_angular_velocities[index] > 0.0:
            self.ship.leg_angular_velocities[index] = 0.0
        self.ship.leg_angles[index] = angle

    def _leg_tip_velocity(self, leg_index: int) -> np.ndarray:
        """Return the world-space tip velocity including joint rotation."""
        if self.ship is None:
            return np.zeros(2, dtype=np.float64)
        _, center, axis, _, half_extents = self._leg_geometry(leg_index)
        foot_center = center + axis * half_extents[1]
        ship_to_foot = foot_center - self.ship.position
        rigid_tip_velocity = self.ship.velocity + self.ship.angular_velocity * np.array(
            [-ship_to_foot[1], ship_to_foot[0]],
            dtype=np.float64,
        )
        leg_vector = foot_center - center
        joint_tangent = np.array([-leg_vector[1], leg_vector[0]], dtype=np.float64)
        return rigid_tip_velocity + joint_tangent * self.ship.leg_angular_velocities[leg_index]

    def _leg_impact_speed(self, body: BodyState, leg_index: int) -> float:
        """Compute inward tip speed for one landing leg against a body surface."""
        if self.ship is None:
            return 0.0
        _, center, axis, _, half_extents = self._leg_geometry(leg_index)
        tip = center + axis * half_extents[1]
        tip_velocity = self._leg_tip_velocity(leg_index)
        _, normal = self._leg_circle_penetration(body, leg_index)
        relative = tip_velocity - body.velocity
        return max(0.0, -float(np.dot(relative, normal)))

    def _leg_geometry(
        self,
        leg_index: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return anchor, box center, long axis, side axis, and half-extents for one leg."""
        if self.ship is None:
            raise RuntimeError("Simulation must be reset before requesting geometry.")
        right, up = _basis(self.ship.angle)
        anchor_local = ship_leg_local_anchors(self.scenario.ship.radius)[leg_index]
        anchor_world = self.ship.position + right * anchor_local[0] + up * anchor_local[1]
        side_sign = -1.0 if leg_index == 0 else 1.0
        axis = _unit(side_sign * right * sin(self.ship.leg_angles[leg_index]) - up * cos(self.ship.leg_angles[leg_index]))
        side = np.array([axis[1], -axis[0]], dtype=np.float64)
        half_extents = ship_leg_half_extents(self.scenario.ship.radius)
        center = anchor_world + axis * (ship_leg_top_gap(self.scenario.ship.radius) + half_extents[1])
        return anchor_world, center, axis, side, half_extents

    def _leg_circle_penetration(self, body: BodyState, leg_index: int) -> tuple[float, np.ndarray]:
        """Return penetration depth and normal for one rectangular leg against one body circle."""
        _, center, axis, side, half_extents = self._leg_geometry(leg_index)
        delta = body.position - center
        local = np.array(
            [np.dot(delta, side), np.dot(delta, axis)],
            dtype=np.float64,
        )
        closest_local = np.clip(local, -half_extents, half_extents)
        closest_world = center + side * closest_local[0] + axis * closest_local[1]
        separation = closest_world - body.position
        distance = _norm(separation)
        if distance <= EPSILON:
            normal = _unit(center - body.position)
        else:
            normal = separation / distance
        return max(0.0, body.config.radius - distance), normal

    def _refresh_ship_derivatives(
        self,
        bodies: list[BodyState],
        total_acceleration: np.ndarray,
        total_angular_acceleration: float,
    ) -> None:
        """Refresh derived fields such as local velocity and rotation direction."""
        if self.ship is None:
            return
        right, up = _basis(self.ship.angle)
        self.ship.acceleration = total_acceleration
        self.ship.angular_acceleration = total_angular_acceleration
        self.ship.rotation_direction = float(np.sign(self.ship.angular_velocity))
        self.ship.local_velocity = np.array(
            [np.dot(self.ship.velocity, right), np.dot(self.ship.velocity, up)],
            dtype=np.float64,
        )
        self.ship.local_acceleration = np.array(
            [np.dot(self.ship.acceleration, right), np.dot(self.ship.acceleration, up)],
            dtype=np.float64,
        )
        self.ship.current_mass = self.current_mass()

    def _sample_planet_phases(self) -> None:
        """Freeze the planet angles used for the current episode reset."""
        self._planet_phases = {}
        for body in self.scenario.planets:
            if self.scenario.rules.randomize_planet_phases_on_reset:
                self._planet_phases[body.name] = float(self._rng.uniform(0.0, tau))
            elif body.phase is None:
                self._planet_phases[body.name] = float(self._rng.uniform(0.0, tau))
            else:
                self._planet_phases[body.name] = body.phase

    @staticmethod
    def _find_body_state(body_name: str, bodies: list[BodyState]) -> BodyState:
        """Return a body state by name or raise a descriptive error."""
        for body in bodies:
            if body.name == body_name:
                return body
        raise KeyError(f"Unable to find body {body_name}")
