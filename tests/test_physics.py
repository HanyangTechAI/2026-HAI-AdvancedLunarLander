"""Focused physics regression tests for reset and scenario rules."""

from pathlib import Path

import numpy as np

from advanced_lunar_lander.config import load_scenario
from advanced_lunar_lander.sim.physics import SolarSystemSimulation


def test_fixed_planet_phases_reset_to_same_positions() -> None:
    """Bodies with explicit phases should return to the same orbit angle on reset."""
    simulation = SolarSystemSimulation(load_scenario(Path("configs/default_solar_system.toml")))

    first = simulation.reset()
    second = simulation.reset()

    first_aster = next(body for body in first.bodies if body.name == "Aster")
    second_aster = next(body for body in second.bodies if body.name == "Aster")
    assert np.allclose(first_aster.position, second_aster.position)


def test_randomized_planet_phases_change_between_resets() -> None:
    """Bodies without fixed phases should start at different angles on later resets."""
    simulation = SolarSystemSimulation(load_scenario(Path("configs/lab_solar_system.toml")))
    simulation.set_seed(123)

    first = simulation.reset()
    second = simulation.reset()

    first_aster = next(body for body in first.bodies if body.name == "Aster")
    second_aster = next(body for body in second.bodies if body.name == "Aster")
    assert not np.allclose(first_aster.position, second_aster.position)


def test_leg_joint_motor_restores_compressed_leg() -> None:
    """Leg joints should extend back outward like the original LunarLander legs."""
    simulation = SolarSystemSimulation(load_scenario(Path("configs/default_solar_system.toml")))
    simulation.reset()

    lower = simulation.scenario.ship.leg_joint_lower_angle
    upper = simulation.scenario.ship.leg_joint_upper_angle
    simulation.ship.leg_angles[:] = lower
    simulation.ship.leg_angular_velocities[:] = 0.0

    simulation.step(np.zeros(4, dtype=np.float64))

    assert simulation.ship.leg_angles[0] > lower
    assert simulation.ship.leg_angles[1] > lower
    assert np.all(simulation.ship.leg_angles <= upper + 1e-6)


def test_offset_thruster_keeps_torque_but_flips_linear_direction() -> None:
    """J/L should keep the same spin direction while moving opposite laterally."""
    simulation = SolarSystemSimulation(load_scenario(Path("configs/default_solar_system.toml")))
    simulation.reset()

    result = simulation.step(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64))

    assert result.ship.velocity[0] < 0.0
    assert result.ship.angular_velocity > 0.0


def test_qe_constant_rotation_mode_sets_target_spin() -> None:
    """Default QE mode should behave like a direct constant angular-speed control."""
    simulation = SolarSystemSimulation(load_scenario(Path("configs/default_solar_system.toml")))
    simulation.reset()

    result = simulation.step(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))

    assert result.ship.angular_velocity == simulation.scenario.ship.constant_rotation_speed


def test_qe_torque_rotation_mode_remains_available() -> None:
    """QE torque mode should still work when enabled in the scenario."""
    scenario = load_scenario(Path("configs/default_solar_system.toml"))
    scenario.ship.rotation_control_mode = "torque"
    simulation = SolarSystemSimulation(scenario)
    simulation.reset()

    result = simulation.step(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))

    assert 0.0 < result.ship.angular_velocity < simulation.scenario.ship.constant_rotation_speed
    assert result.ship.angular_acceleration > 0.0
