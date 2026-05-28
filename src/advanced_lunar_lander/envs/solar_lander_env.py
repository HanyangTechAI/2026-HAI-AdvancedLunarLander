"""Gymnasium wrapper around the shared solar lander simulation.

The environment does not implement its own physics. Instead, it delegates all
state evolution to `SolarSystemSimulation` and focuses on RL-facing concerns:

- action space definition
- observation vector assembly
- reward shaping
- episode termination and debug info packaging
"""

from __future__ import annotations

from math import cos, sin
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from advanced_lunar_lander.config import load_scenario
from advanced_lunar_lander.rewards import compute_lander_reward
from advanced_lunar_lander.sim.models import BodyState, ScenarioConfig, StepResult
from advanced_lunar_lander.sim.physics import SolarSystemSimulation, ship_hull_local_points


class AdvancedLunarLanderEnv(gym.Env[np.ndarray, np.ndarray]):
    """Continuous-control RL environment for the interplanetary lander task."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        scenario_path: str | Path | None = None,
        scenario: ScenarioConfig | None = None,
        render_mode: str | None = None,
        render_width: int = 960,
        render_height: int = 720,
    ) -> None:
        """Create an environment from a scenario object or scenario file."""
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode: {render_mode}")
        self.render_mode = render_mode
        self.render_width = render_width
        self.render_height = render_height
        self._render_surface = None
        if scenario is None:
            if scenario_path is None:
                scenario_path = Path(__file__).resolve().parents[3] / "configs" / "env" / "default_solar_system.toml"
            scenario = load_scenario(scenario_path)
        self.scenario = scenario.clone()
        self.simulation = SolarSystemSimulation(self.scenario)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.result = self.simulation.reset()
        observation = self._build_observation(self.result)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=observation.shape,
            dtype=np.float32,
        )
        self._last_target_distance = self._target_surface_distance(self.result.bodies)
        self._last_source_distance = self._source_surface_distance(self.result.bodies)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the environment and return the first observation and info."""
        super().reset(seed=seed)
        if options and "scenario_path" in options:
            self.scenario = load_scenario(options["scenario_path"]).clone()
            self.simulation = SolarSystemSimulation(self.scenario)
        self.simulation.set_seed(seed)
        self.result = self.simulation.reset()
        self._last_target_distance = self._target_surface_distance(self.result.bodies)
        self._last_source_distance = self._source_surface_distance(self.result.bodies)
        return self._build_observation(self.result), self._build_info(self.result)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance the simulation by one physics step."""
        self.result = self.simulation.step(action)
        observation = self._build_observation(self.result)
        reward = self._build_reward(self.result, np.asarray(action, dtype=np.float64))
        info = self._build_info(self.result)
        return observation, reward, self.result.terminated, self.result.truncated, info

    def render(self) -> np.ndarray | None:
        """Render the current environment state as an RGB frame."""
        if self.render_mode != "rgb_array":
            return None

        import pygame

        if self._render_surface is None:
            pygame.init()
            self._render_surface = pygame.Surface((self.render_width, self.render_height))

        surface = self._render_surface
        surface.fill((7, 10, 18))
        camera_center, zoom = self._render_camera()

        for body in self.result.bodies:
            position = self._render_world_to_screen(body.position, camera_center, zoom)
            radius = max(3, int(body.config.radius * zoom))
            pygame.draw.circle(surface, body.config.color, position, radius)
            if body.name == self.scenario.mission.target_planet:
                pygame.draw.circle(surface, (255, 232, 128), position, radius + 4, 2)

        for polygon in self.simulation.leg_polygons():
            points = [self._render_world_to_screen(point, camera_center, zoom) for point in polygon]
            pygame.draw.polygon(surface, (185, 190, 210), points)
            pygame.draw.polygon(surface, (36, 42, 56), points, 1)

        hull_points = [
            self._render_world_to_screen(self._ship_local_to_world(point), camera_center, zoom)
            for point in ship_hull_local_points(self.scenario.ship.radius)
        ]
        pygame.draw.polygon(surface, self.scenario.ship.color, hull_points)
        pygame.draw.polygon(surface, (25, 28, 36), hull_points, 2)

        if self.result.terminated or self.result.truncated:
            color = (120, 245, 160) if self.result.success else (255, 105, 105)
            pygame.draw.rect(surface, color, pygame.Rect(0, 0, self.render_width, 8))

        frame = pygame.surfarray.array3d(surface)
        return np.transpose(frame, (1, 0, 2)).copy()

    def close(self) -> None:
        self._render_surface = None

    def _build_reward(self, result: StepResult, action: np.ndarray) -> float:
        """Compute a shaped reward that encourages progress and safe landing."""
        target_distance = self._target_surface_distance(result.bodies)
        source_distance = self._source_surface_distance(result.bodies)

        target = next(
            body for body in result.bodies
            if body.name == self.scenario.mission.target_planet
        )

        ship_pos = np.asarray(result.ship.position, dtype=np.float64)
        ship_vel = np.asarray(result.ship.velocity, dtype=np.float64)
        target_pos = np.asarray(target.position, dtype=np.float64)
        target_vel = np.asarray(target.velocity, dtype=np.float64)

        to_target = target_pos - ship_pos
        to_target_norm = np.linalg.norm(to_target) + 1e-6
        target_direction = to_target / to_target_norm

        relative_velocity = ship_vel - target_vel
        target_approach_speed = float(np.dot(relative_velocity, target_direction))

        reward = compute_lander_reward(
            previous_target_distance=self._last_target_distance,
            target_distance=target_distance,
            previous_source_distance=self._last_source_distance,
            source_distance=source_distance,
            target_approach_speed=target_approach_speed,
            action=action,
            angular_velocity=result.ship.angular_velocity,
            local_velocity_x=result.ship.local_velocity[0],
            local_velocity_y=result.ship.local_velocity[1],
            leg_contacts=result.ship.leg_contacts,
            contact=result.contact,
            success=result.success,
            terminated=result.terminated,
            truncated=result.truncated,
            status=result.status,
            target_planet=self.scenario.mission.target_planet,
        )
        self._last_target_distance = target_distance
        self._last_source_distance = source_distance
        return reward

    def _build_observation(self, result: StepResult) -> np.ndarray:
        """Flatten ship and celestial-body state into a single observation vector."""
        ship = result.ship
        features: list[float] = [
            result.elapsed_time,
            ship.position[0],
            ship.position[1],
            ship.velocity[0],
            ship.velocity[1],
            ship.acceleration[0],
            ship.acceleration[1],
            np.cos(ship.angle),
            np.sin(ship.angle),
            ship.angle,
            ship.angular_velocity,
            ship.angular_acceleration,
            ship.rotation_direction,
            ship.fuel,
            ship.current_mass,
            ship.local_velocity[0],
            ship.local_velocity[1],
            ship.local_acceleration[0],
            ship.local_acceleration[1],
            ship.leg_contacts[0],
            ship.leg_contacts[1],
        ]

        for body in result.bodies:
            features.extend(self._body_features(body))

        return np.asarray(features, dtype=np.float32)

    def _body_features(self, body: BodyState) -> list[float]:
        """Return the per-body slice appended to the global observation vector."""
        config = body.config
        return [
            body.position[0],
            body.position[1],
            body.velocity[0],
            body.velocity[1],
            config.radius,
            config.gravity_parameter,
            config.orbit_radius,
            config.orbit_period,
            float(config.name == self.scenario.mission.target_planet),
            float(config.name == self.scenario.mission.source_planet),
            float(config.kind == "sun"),
        ]

    def _build_info(self, result: StepResult) -> dict[str, Any]:
        """Expose a human-readable diagnostic bundle alongside the observation."""
        info = {
            "status": result.status,
            "reason": result.reason,
            "success": result.success,
            "elapsed_time": result.elapsed_time,
            "step_count": result.step_count,
            "target_distance": self._target_surface_distance(result.bodies),
            "source_distance": self._source_surface_distance(result.bodies),
            "ship": {
                "position": result.ship.position.copy(),
                "velocity": result.ship.velocity.copy(),
                "acceleration": result.ship.acceleration.copy(),
                "angle": result.ship.angle,
                "angular_velocity": result.ship.angular_velocity,
                "angular_acceleration": result.ship.angular_acceleration,
                "rotation_direction": result.ship.rotation_direction,
                "leg_contacts": result.ship.leg_contacts.copy(),
                "leg_angles": result.ship.leg_angles.copy(),
                "leg_angular_velocities": result.ship.leg_angular_velocities.copy(),
                "fuel": result.ship.fuel,
                "current_mass": result.ship.current_mass,
                "cumulative_hull_impact": result.ship.cumulative_hull_impact,
                "cumulative_leg_impacts": result.ship.cumulative_leg_impacts.copy(),
                "cumulative_total_impact": result.ship.cumulative_total_impact,
            },
            "contact": None,
            "bodies": [
                {
                    "name": body.name,
                    "kind": body.kind,
                    "position": body.position.copy(),
                    "velocity": body.velocity.copy(),
                    "radius": body.config.radius,
                    "gravity_parameter": body.config.gravity_parameter,
                }
                for body in result.bodies
            ],
        }
        if result.contact is not None:
            info["contact"] = {
                "body_name": result.contact.body_name,
                "relative_speed": result.contact.relative_speed,
                "angular_speed": result.contact.angular_speed,
                "tilt_error": result.contact.tilt_error,
                "safe_speed": result.contact.safe_speed,
                "safe_spin": result.contact.safe_spin,
                "landed": result.contact.landed,
                "hull_contact": result.contact.hull_contact,
                "stable_time": result.contact.stable_time,
            }
        return info

    def _target_surface_distance(self, bodies: list[BodyState]) -> float:
        """Measure ship-to-target distance using surface-to-surface separation."""
        target = next(body for body in bodies if body.name == self.scenario.mission.target_planet)
        return self.simulation.surface_distance_to(target)
    def _source_surface_distance(self, bodies: list[BodyState]) -> float:
        """Measure ship-to-source distance using surface-to-surface separation."""
        source = next(body for body in bodies if body.name == self.scenario.mission.source_planet)
        return self.simulation.surface_distance_to(source)

    def _render_camera(self) -> tuple[np.ndarray, float]:
        mission_bodies = [
            body
            for body in self.result.bodies
            if body.name in {self.scenario.mission.source_planet, self.scenario.mission.target_planet}
        ]
        if not mission_bodies:
            mission_bodies = self.result.bodies

        min_point = np.array(self.result.ship.position, dtype=np.float64)
        max_point = np.array(self.result.ship.position, dtype=np.float64)
        for body in mission_bodies:
            min_point = np.minimum(min_point, body.position - body.config.radius)
            max_point = np.maximum(max_point, body.position + body.config.radius)

        ship_radius = self.scenario.ship.radius * 4.0
        min_point = np.minimum(min_point, self.result.ship.position - ship_radius)
        max_point = np.maximum(max_point, self.result.ship.position + ship_radius)

        center = (min_point + max_point) * 0.5
        span = np.maximum(max_point - min_point, 1.0) * 1.28
        zoom_x = self.render_width * 0.88 / span[0]
        zoom_y = self.render_height * 0.82 / span[1]
        zoom = max(min(zoom_x, zoom_y), 1e-6)
        return center, zoom

    def _render_world_to_screen(self, world_position: np.ndarray, camera_center: np.ndarray, zoom: float) -> tuple[int, int]:
        x = self.render_width // 2 + int((world_position[0] - camera_center[0]) * zoom)
        y = self.render_height // 2 - int((world_position[1] - camera_center[1]) * zoom)
        return x, y

    def _ship_local_to_world(self, local_point: np.ndarray) -> np.ndarray:
        angle = self.result.ship.angle
        right = np.array([cos(angle), sin(angle)], dtype=np.float64)
        up = np.array([-sin(angle), cos(angle)], dtype=np.float64)
        return self.result.ship.position + right * local_point[0] + up * local_point[1]
