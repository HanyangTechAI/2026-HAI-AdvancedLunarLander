"""Core physics loop for the Advanced Lunar Lander simulator.

This module keeps the "game rules" independent from pygame and Gymnasium.
Anything that updates orbital positions, computes gravity, integrates the ship
state, or decides whether a landing is safe belongs here.
"""

from __future__ import annotations

from math import acos, atan2, cos, sin, tau

import numpy as np

from advanced_lunar_lander.sim.models import BodyState, ContactReport, ScenarioConfig, ShipState, StepResult, wrap_angle

EPSILON = 1e-9
ANGULAR_REST_EPSILON = 0.06
ANGULAR_REST_ACCEL_EPSILON = 1e-6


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


def ship_leg_local_segments(radius: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return leg segments anchored at the lower ends of the AND-gate hull."""
    return [
        (
            np.array([-0.9 * radius, -0.98 * radius], dtype=np.float64),
            np.array([-1.18 * radius, -1.42 * radius], dtype=np.float64),
        ),
        (
            np.array([0.9 * radius, -0.98 * radius], dtype=np.float64),
            np.array([1.18 * radius, -1.42 * radius], dtype=np.float64),
        ),
    ]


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
        self.reset()

    @property
    def dt(self) -> float:
        """Expose the configured physics time step."""
        return self.scenario.time_step

    def clone(self) -> "SolarSystemSimulation":
        """Create a fresh simulation from the same scenario definition."""
        return SolarSystemSimulation(self.scenario)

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
            angle = body.phase + (tau * time_value / max(body.orbit_period, EPSILON))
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
        # Only J/L and Q/E should contribute rotational torque in the current design.
        total_angular_acceleration = angular_acceleration

        self.ship.velocity = self.ship.velocity + total_acceleration * self.dt
        self.ship.position = self.ship.position + self.ship.velocity * self.dt
        self.ship.angular_velocity = self.ship.angular_velocity + total_angular_acceleration * self.dt
        if (
            abs(total_angular_acceleration) <= ANGULAR_REST_ACCEL_EPSILON
            and abs(self.ship.angular_velocity) <= ANGULAR_REST_EPSILON
        ):
            self.ship.angular_velocity = 0.0
        self.ship.angle = wrap_angle(self.ship.angle + self.ship.angular_velocity * self.dt)
        self.ship.fuel = max(0.0, self.ship.fuel - fuel_spent)
        self.ship.last_action = scaled_action

        self.elapsed_time += self.dt
        self.step_count += 1

        bodies = self.body_states_at(self.elapsed_time)
        self._refresh_ship_derivatives(bodies, total_acceleration, total_angular_acceleration)
        contact = self._evaluate_contact(bodies)
        self.last_contact = contact

        terminated = False
        truncated = False
        success = False

        if contact is not None:
            if contact.landed and contact.body_name == self.scenario.mission.target_planet:
                terminated = True
                success = True
                self._status = "landed"
                self._reason = f"Successful landing on {contact.body_name}"
            elif contact.landed:
                terminated = True
                self._status = "landed_wrong_body"
                self._reason = f"Soft landing on non-target body {contact.body_name}"
            else:
                terminated = True
                self._status = "crashed"
                self._reason = f"Unsafe impact on {contact.body_name}"
        elif _norm(self.ship.position) > self.scenario.world_boundary:
            terminated = True
            self._status = "escaped"
            self._reason = "Ship left the configured world boundary"

        if self.step_count >= self.scenario.max_episode_steps and not terminated:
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
        """Return the two line segments used to render and test landing legs."""
        if self.ship is None:
            raise RuntimeError("Simulation must be reset before requesting geometry.")
        right, up = _basis(self.ship.angle)
        return [
            (
                self.ship.position + right * start[0] + up * start[1],
                self.ship.position + right * end[0] + up * end[1],
            )
            for start, end in ship_leg_local_segments(self.scenario.ship.radius)
        ]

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
            fuel=self.scenario.ship.fuel_capacity,
            current_mass=self.scenario.ship.dry_mass,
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
            + right * action[2] * self.scenario.ship.offset_thruster_force
        )
        total_torque = (
            action[2] * self.scenario.ship.offset_thruster_torque
            + action[3] * self.scenario.ship.angular_thruster_torque
        )
        return total_force / mass, total_torque / max(inertia, EPSILON)

    def _evaluate_contact(self, bodies: list[BodyState]) -> ContactReport | None:
        """Check for impact or landing and update the two leg contact flags."""
        if self.ship is None:
            return None

        segments = self.leg_segments()
        leg_tips = [segment[1] for segment in segments]
        closest_body: BodyState | None = None
        closest_penetration = -np.inf
        chosen_leg_contacts = np.zeros(2, dtype=np.float64)

        for body in bodies:
            ship_distance = _norm(self.ship.position - body.position)
            hull_penetration = body.config.radius + self.scenario.ship.radius - ship_distance
            leg_contacts = np.array(
                [
                    float(_norm(leg_tips[0] - body.position) <= body.config.radius + self.scenario.ship.radius * 0.28),
                    float(_norm(leg_tips[1] - body.position) <= body.config.radius + self.scenario.ship.radius * 0.28),
                ],
                dtype=np.float64,
            )
            if hull_penetration > closest_penetration and (hull_penetration > 0.0 or leg_contacts.sum() > 0.0):
                closest_penetration = hull_penetration
                closest_body = body
                chosen_leg_contacts = leg_contacts

        self.ship.leg_contacts = chosen_leg_contacts

        if closest_body is None:
            return None

        relative_velocity = self.ship.velocity - closest_body.velocity
        relative_speed = _norm(relative_velocity)
        ship_up = _basis(self.ship.angle)[1]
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
        landed = (
            closest_body.kind == "planet"
            and within_pad
            and safe_speed
            and safe_tilt
            and safe_spin
            and chosen_leg_contacts.sum() >= 1.0
        )
        return ContactReport(
            body_name=closest_body.name,
            relative_speed=relative_speed,
            angular_speed=abs(self.ship.angular_velocity),
            tilt_error=tilt_error,
            within_pad=within_pad,
            safe_speed=safe_speed,
            safe_tilt=safe_tilt,
            safe_spin=safe_spin,
            landed=landed,
        )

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
        if self._evaluate_contact(bodies) is None:
            self.ship.leg_contacts = np.zeros(2, dtype=np.float64)

    @staticmethod
    def _find_body_state(body_name: str, bodies: list[BodyState]) -> BodyState:
        """Return a body state by name or raise a descriptive error."""
        for body in bodies:
            if body.name == body_name:
                return body
        raise KeyError(f"Unable to find body {body_name}")
