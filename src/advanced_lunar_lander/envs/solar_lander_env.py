"""Gymnasium wrapper around the shared solar lander simulation.

The environment does not implement its own physics. Instead, it delegates all
state evolution to `SolarSystemSimulation` and focuses on RL-facing concerns:

- action space definition
- observation vector assembly
- reward shaping
- episode termination and debug info packaging
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from advanced_lunar_lander.config import load_scenario
from advanced_lunar_lander.sim.models import BodyState, ScenarioConfig, StepResult
from advanced_lunar_lander.sim.physics import SolarSystemSimulation


class AdvancedLunarLanderEnv(gym.Env[np.ndarray, np.ndarray]):
    """Continuous-control RL environment for the interplanetary lander task."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenario_path: str | Path | None = None,
        scenario: ScenarioConfig | None = None,
    ) -> None:
        """Create an environment from a scenario object or scenario file."""
        super().__init__()
        if scenario is None:
            if scenario_path is None:
                scenario_path = Path(__file__).resolve().parents[3] / "configs" / "default_solar_system.toml"
            scenario = load_scenario(scenario_path)
        self.scenario = scenario.clone()
        self.simulation = SolarSystemSimulation(self.scenario)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        observation = self._build_observation(self.simulation.reset())
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=observation.shape,
            dtype=np.float32,
        )
        self._last_target_distance = self._target_surface_distance(self.simulation.body_states_at(0.0))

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
        result = self.simulation.reset()
        self._last_target_distance = self._target_surface_distance(result.bodies)
        return self._build_observation(result), self._build_info(result)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance the simulation by one physics step."""
        result = self.simulation.step(action)
        observation = self._build_observation(result)
        reward = self._build_reward(result, np.asarray(action, dtype=np.float64))
        info = self._build_info(result)
        return observation, reward, result.terminated, result.truncated, info

    def _build_reward(self, result: StepResult, action: np.ndarray) -> float:
        """Compute a shaped reward that encourages progress and safe landing."""
        target_distance = self._target_surface_distance(result.bodies)
        progress_reward = (self._last_target_distance - target_distance) * 0.025
        self._last_target_distance = target_distance

        reward = progress_reward
        reward -= 0.02
        reward -= 0.004 * float(np.linalg.norm(action))
        reward -= 0.0015 * abs(result.ship.angular_velocity)
        reward -= 0.0008 * result.ship.local_velocity[0] * result.ship.local_velocity[0]

        if result.contact is not None and result.contact.body_name == self.scenario.mission.target_planet:
            reward += 0.35 if result.contact.within_pad else -0.15
            reward += 0.25 * float(result.ship.leg_contacts.sum())

        if result.success:
            reward += 350.0
        elif result.terminated:
            if result.status == "landed_wrong_body":
                reward -= 60.0
            else:
                reward -= 140.0
        elif result.truncated:
            reward -= 20.0

        return float(reward)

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
            config.landing_pad_angle,
            config.landing_pad_half_angle,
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
                "leg_health": result.ship.leg_health.copy(),
                "legs_attached": result.ship.legs_attached.copy(),
                "fuel": result.ship.fuel,
                "current_mass": result.ship.current_mass,
                "hull_health": result.ship.hull_health,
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
                "within_pad": result.contact.within_pad,
                "safe_speed": result.contact.safe_speed,
                "safe_tilt": result.contact.safe_tilt,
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
